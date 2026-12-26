"""Optional event-level ranking from pre- and post-encounter motion.

The default changes scores only. The optional context model first updates
coordinates. Both train separately from the original image cascade.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ._core.windows import TrackIndex
from .config import DEVELOPMENT_SEEDS, GEOMETRY_COLUMNS, KEY_COLUMNS, Units
from .contact_timing import TIMING_RECIPE, timing_columns
from .event_context import CONTEXT_RECIPE, contextual_features
from .refinement import COORDINATES, REFINEMENT_RECIPE, fit_refinement, refinement_rows, refine_events
from .io import read_table, require_columns, require_integer, require_unique, sha256, write_json
from .tracks import require_paired_tracks

_PARAMETERS = dict(
    max_iter=180,
    max_leaf_nodes=15,
    min_samples_leaf=30,
    learning_rate=0.055,
    l2_regularization=2.0,
    early_stopping=False,
    random_state=16,
)
_SCHEMA = "ra3d.motion.v1"
_CONTEXT_SCHEMA = "ra3d.motion.v2"
_TIMING_SCHEMA = "ra3d.motion.v3"


def _motion(events, index, units):
    f = events.candidate_frame.to_numpy(np.int64)
    vanished = index.find(events.vanished_track_id.to_numpy(np.int64))
    survivor = index.find(events.survivor_track_id.to_numpy(np.int64))
    pitch = units.pixel_pitch_um
    scale = np.array([pitch, pitch, units.slice_spacing_um])
    out = {}

    def fit(groups, start, stop, prefix):
        # Fit each coordinate and diameter against actual frame offsets. Gaps
        # do not contribute interpolated samples. Extrapolate to the corrected time.
        rows, keep = index.window(groups, f, start, stop)
        t = index.frames[rows] - f[:, None]
        values = np.concatenate([index.points[rows] * scale, index.diameter[rows, None] * pitch], axis=2)
        values[~keep] = np.nan
        n = keep.sum(axis=1)
        count = np.maximum(n, 1)
        mean_t = (keep * t).sum(axis=1) / count
        mean = np.nansum(values, axis=1) / count[:, None]
        mean[n == 0] = np.nan
        centered = values - mean[:, None, :]
        weights = keep * (t - mean_t[:, None])
        sum_sq = (weights**2).sum(axis=1)
        slope = np.nansum(centered * weights[:, :, None], axis=1) / np.where(n >= 2, sum_sq, np.nan)[:, None]
        intercept = mean - slope * mean_t[:, None]
        residual = centered - weights[:, :, None] * slope[:, None, :]
        rms = np.sqrt(np.nansum(residual**2, axis=1) / count[:, None])
        rms[n < 3] = np.nan
        out.update(
            {
                f"{prefix}_count": n,
                f"{prefix}_gap": np.where(keep, abs(t), 100).min(axis=1),
                f"{prefix}_diameter": mean[:, 3],
                f"{prefix}_growth": slope[:, 3],
                f"{prefix}_diameter_rms": rms[:, 3],
                f"{prefix}_xy_rms": np.hypot(rms[:, 0], rms[:, 1]),
                f"{prefix}_z_rms": rms[:, 2],
                f"{prefix}_speed_xy": np.hypot(slope[:, 0], slope[:, 1]),
                f"{prefix}_speed_z": slope[:, 2],
            }
        )
        return intercept[:, :3], slope[:, :3], mean[:, 3]

    a, va, da = fit(vanished, -16, -3, "vanished")
    b, vb, db = fit(survivor, -16, -3, "survivor")
    c, vc, dc = fit(survivor, 3, 16, "post")

    def distance(name, delta):
        out[name + "_xy"] = np.hypot(delta[:, 0], delta[:, 1])
        out[name + "_z"] = abs(delta[:, 2])

    distance("parents", a - b)
    distance("survivor_post", b - c)
    distance("vanished_post", a - c)
    distance("relative_velocity", va - vb)
    distance("survivor_delta_v", vb - vc)
    distance("vanished_delta_v", va - vc)
    # Same-density coalescence is a hypothesis, not a hard veto.
    fraction = (da**3 / (da**3 + db**3))[:, None]
    distance("centroid", a * fraction + b * (1 - fraction) - c)
    distance("momentum", va * fraction + vb * (1 - fraction) - vc)
    out["relative_centroid"] = out["centroid_xy"] / (
        np.fmin(out["vanished_post_xy"], out["survivor_post_xy"]) + 2
    )
    out["relative_momentum"] = out["momentum_xy"] / (
        np.fmin(out["vanished_delta_v_xy"], out["survivor_delta_v_xy"]) + 0.5
    )
    out["diameter_change"] = dc - db
    out["diameter_residual"] = (da**3 + db**3) ** (1 / 3) - dc
    out["diameter_abs_error"] = abs(out["diameter_residual"])
    out["contact_margin"] = np.linalg.norm(a - b, axis=1) - (da + db) / 2
    rel = va - vb
    closest = np.sum((b - a) * rel, axis=1) / (np.sum(rel**2, axis=1) + 1e-9)
    out["closest_offset"] = closest
    out["closest_separation"] = np.linalg.norm(a - b + closest[:, None] * rel, axis=1)
    out["velocity_alignment"] = np.sum((vc - vb) * rel, axis=1) / (
        np.linalg.norm(vc - vb, axis=1) * np.linalg.norm(rel, axis=1) + 1e-9
    )
    return pd.DataFrame(out)


def event_features(events, tracks, units=Units()):
    """Build evidence for one complete scene. Never consume truth or training metadata."""
    if events.empty:
        raise ValueError("Cannot construct training features from an empty event table")
    require_integer(events, KEY_COLUMNS, name="events")
    require_columns(
        events, ["x_um", "y_um", "score", "_lineage_rank", "_policy_score"], name="events", finite=True
    )
    if "synth_seed" in events and events.synth_seed.nunique(dropna=False) != 1:
        raise ValueError("Rerank a single scene at a time")
    if "paper_score" in events:
        raise ValueError("These events have already been reranked")
    if events.vanished_track_id.eq(events.survivor_track_id).any():
        raise ValueError("Each event must have two distinct tracks")
    p = events.reset_index(drop=True)
    features = p[["score", "_lineage_rank", "_policy_score"]].copy()
    features["below_best"] = p.groupby("vanished_track_id").score.transform("max") - p.score
    # Compare only against *other* proposals. This includes a nearby alternative
    # with a different vanished ID that would not incur a lineage penalty.
    xyz = p[["candidate_frame", "x_um", "y_um"]].to_numpy(float) / [5, 350, 350]
    pairs = cKDTree(xyz).query_pairs(2.5, output_type="ndarray")
    i, j = pairs.T
    dxy = np.linalg.norm(xyz[i, 1:] - xyz[j, 1:], axis=1)
    dt = abs(xyz[i, 0] - xyz[j, 0])
    score = p.score.to_numpy(float)
    for name, radius in (("near", 1.0), ("wide", 1.75)):
        keep = (dxy <= radius) & (dt <= radius)
        best = np.zeros(len(p))
        np.maximum.at(best, i[keep], score[j[keep]])
        np.maximum.at(best, j[keep], score[i[keep]])
        features[f"{name}_competitor"] = best
        features[f"{name}_margin"] = score - best

    index = TrackIndex(tracks)
    motion = pd.concat(
        [_motion(p.iloc[i : i + 8192], index, units) for i in range(0, len(p), 8192)], ignore_index=True
    )
    return pd.concat([features, motion], axis=1)


def event_targets(events, truth):
    """Credit exactly one prediction per recoverable event in paper score order."""
    require_integer(truth, ["frame"], name="truth")
    require_columns(truth, ["x_um", "y_um"], finite=True, name="truth")
    truth = truth.assign(z_um=0.0, collision_event_id=np.arange(len(truth)))
    edges = candidate_truth_adjacency(events.assign(z_um=0.0), truth)
    matched, _ = incremental_maximum_matching(np.argsort(-events.score.to_numpy(), kind="stable"), edges)
    return np.isin(np.arange(len(events)), list(matched)).astype(np.int8)


def development_scene(root, seed):
    """Read one development scene from the pinned RA3D release."""
    if seed not in DEVELOPMENT_SEEDS:
        raise ValueError(f"Not a development scene: {seed}")
    root = Path(root)
    paths = [
        f"predictions/3d/train/seed{seed}.parquet",
        f"tracking/train/seed{seed}/smoothedtrajs.parquet",
        f"labels/train/seed{seed}/collision_events.parquet",
    ]
    events, tracks, truth = [read_table(root / path) for path in paths]
    if not events.synth_seed.eq(seed).all():
        raise ValueError(f"Unexpected scene ID in {paths[0]}")
    events["score"] = events.relation_attention_3d
    return events, tracks, truth, {path: sha256(root / path) for path in paths}


def fit_ranker(parts):
    """Fit a single event classifier from (features, labels) pairs."""
    x, y = zip(*parts, strict=True)
    return HistGradientBoostingClassifier(**_PARAMETERS).fit(
        pd.concat(x, ignore_index=True), np.concatenate(y)
    )


def released_proposals(events, source, scores, seed):
    """Join published OOF events to the exact paper92 rows used to predict them."""
    from .cascade import describe_events

    require_integer(
        events, ["_source_index", "identity_candidate_frame", *KEY_COLUMNS[:2], "vanished_end_frame"]
    )
    require_unique(events, ["_source_index"], name="events")
    idx = events._source_index.to_numpy(np.int64)
    if np.any((idx < 0) | (idx >= len(source))):
        raise ValueError("A released event points outside its source table")
    if scores.shape != (len(source),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected a finite base probability per paper92 row")
    matched = source.iloc[idx]
    for key in [*KEY_COLUMNS, "vanished_end_frame"]:
        field = "identity_candidate_frame" if key == "candidate_frame" else key
        if not np.array_equal(events[field].to_numpy(), matched[key].to_numpy()):
            raise ValueError(f"Released source row mismatch for {key} in scene {seed}")
    return describe_events(events.copy(), source, scores, seed)


def _context_inputs(root, seed, predictions, tracks, files):
    from .workflow import _geometry_tracks

    def record(name):
        path = Path(root) / name
        files[name] = sha256(path)
        return path

    source = pd.read_parquet(
        record(f"features/train/seed{seed}/paper92.parquet"),
        columns=[*KEY_COLUMNS, *GEOMETRY_COLUMNS, "vanished_end_frame", "image_enriched"],
    )
    scores = np.load(record(f"scores/outer_seed{seed}.npy"), allow_pickle=False)
    geometry = _geometry_tracks(tracks, record(f"tracking/train/seed{seed}/trajectory3d.parquet"))
    return released_proposals(predictions, source, scores, seed), geometry


def cross_fit_refinement(
    events, parts, truths, frame_ranges, units, *, event_context, contact_timing=False, progress=None
):
    """Correct each training scene using regressions fitted without that scene."""
    examples = {s: refinement_rows(events[s], parts[s][0], truths[s]) for s in events}
    corrected, training = {}, {}
    for seed, table in events.items():
        local = fit_refinement(examples, [s for s in events if s != seed])
        features = parts[seed][0]
        updated = refine_events(table, features, local, frame_range=frame_ranges[seed])
        if event_context:
            features = contextual_features(updated, features, units[seed], contact_timing=contact_timing)
        labels = event_targets(updated, truths[seed])
        corrected[seed], training[seed] = updated, (features, labels)
        if progress:
            progress({"stage": "refine_coordinates", "held_out": seed, "matched": int(labels.sum())})
    return corrected, training, examples


def ranker_folds(events, parts):
    """Evaluate the last classifier conditional on previously cross-fitted inputs."""
    held = {}
    for seed, (features, _) in parts.items():
        model = fit_ranker([part for key, part in parts.items() if key != seed])
        held[seed] = rank_events(events[seed], features, model, original_score="proposal_score")
    return held


def development_metrics(tables, truths, *, strict, review_budgets=()):
    from .evaluation import event_curve, review_budget

    budgets = tuple(review_budgets)

    curve, stats = event_curve(tables, truths)
    stats["max_f1"] = float(curve.f1.max())
    stats["per_scene_ap"] = {
        seed: event_curve({seed: table}, {seed: truths[seed]})[1]["event_ap"] if len(truths[seed]) else None
        for seed, table in tables.items()
    }
    r90 = curve[curve.recall >= 0.9]
    stats["first_at_90"] = None if r90.empty else r90.iloc[0].to_dict()
    if budgets:
        stats["review_budgets"] = {"projected": [review_budget(curve, n) for n in budgets]}
    if strict:
        del curve, r90
        strict_curve, stats["strict_3d"] = event_curve(
            tables, truths, projected_xy=False, frame_tolerance=2, xy_tolerance_um=100, z_tolerance_um=500
        )
        if budgets:
            stats["review_budgets"]["strict_3d"] = [review_budget(strict_curve, n) for n in budgets]
    return stats


def train_reranker(
    root,
    output,
    cpu_threads=4,
    *,
    event_context=False,
    contact_timing=False,
    validate=False,
    progress=None,
    image_folds=None,
):
    """Build a separate optional model. This function never reads terminal files."""
    import skops.io as sio

    from .extended_motion import extended_event_features

    event_context = event_context or contact_timing
    root, output = Path(root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty reranker directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    parts, events, truths, ranges = {}, {}, {}, {}
    if image_folds is None:
        seeds = DEVELOPMENT_SEEDS
        units = {s: Units() for s in seeds}
        files = {}
    else:
        from .image_folds import load_image_folds
        from .tracks import read_tracks
        from .workflow import _geometry_tracks

        seeds, units, files = load_image_folds(root, image_folds, require_raw=event_context)
    with threadpool_limits(limits=cpu_threads):
        for seed in seeds:
            if image_folds is None:
                p, tracks, truth, hashes = development_scene(root, seed)
                files.update(hashes)
                if event_context:
                    p, raw = _context_inputs(root, seed, p, tracks, files)
            else:
                scene = root / f"train/scene{seed}"
                p = read_table(Path(image_folds) / f"scene{seed}/predictions.parquet")
                if p.empty or not p.synth_seed.eq(seed).all():
                    raise ValueError(f"Unexpected image proposal scene {seed}")
                tracks = read_tracks(scene / "tracks.parquet")
                truth = read_table(scene / "truth.parquet")
                if event_context:
                    raw = _geometry_tracks(tracks, scene / "candidate_tracks.parquet")
            if event_context:
                features = extended_event_features(
                    p, tracks, raw, units[seed], directional=True, contact_timing=contact_timing
                )
                ranges[seed] = (int(tracks.frame.min()), int(tracks.frame.max()))
                del raw
            else:
                features = event_features(p, tracks, units[seed])
            events[seed], truths[seed] = p, truth
            parts[seed] = features, None if event_context else event_targets(p, truth)
            if progress:
                progress({"stage": "motion", "held_out": seed, "proposals": len(p)})
        baselines = {"paper" if image_folds is None else "image": events}
        if event_context:
            events, parts, examples = cross_fit_refinement(
                events,
                parts,
                truths,
                ranges,
                units,
                event_context=True,
                contact_timing=contact_timing,
                progress=progress,
            )
            baselines["corrected"] = events
        if validate:
            baselines["context" if event_context else "motion"] = ranker_folds(events, parts)
            results = {k: development_metrics(v, truths, strict=event_context) for k, v in baselines.items()}
        ranker = fit_ranker(list(parts.values()))
        model = {"ranker": ranker, "refinement": fit_refinement(examples, seeds)} if event_context else ranker
    path = output / "reranker.skops"
    sio.dump(model, path)
    config = {
        "schema": _CONTEXT_SCHEMA if event_context else _SCHEMA,
        "sklearn_version": sklearn.__version__,
        "training_scenes": list(seeds),
        "training_files": files,
        "events": sum(len(x) for x, y in parts.values()),
        "matched": sum(int(y.sum()) for _, y in parts.values()),
        "features": list(ranker.feature_names_in_),
        "parameters": _PARAMETERS,
        "sha256": sha256(path),
    }
    if event_context:
        config.update(refinement=REFINEMENT_RECIPE, event_context=CONTEXT_RECIPE)
    if contact_timing:
        config.update(schema=_TIMING_SCHEMA, contact_timing=TIMING_RECIPE)
    if image_folds is not None:
        config["source"] = "prepared_image_folds"
    if validate:
        key = "released" if image_folds is None else "prepared"
        config[f"development_conditional_on_{key}_proposals"] = results
    write_json(config, output / "reranker.json")
    return config


def load_reranker(directory):
    import skops.io as sio

    from .models import TRUSTED_SKLEARN_TYPES

    root = Path(directory)
    config = json.loads((root / "reranker.json").read_text())
    if (
        config.get("schema") not in (_SCHEMA, _CONTEXT_SCHEMA, _TIMING_SCHEMA)
        or config.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError("Incompatible RA3D reranker schema or scikit-learn version")
    timing = timing_columns(config, enabled=config["schema"] == _TIMING_SCHEMA)
    context = config["schema"] in (_CONTEXT_SCHEMA, _TIMING_SCHEMA)
    if context:
        if config.get("event_context") != CONTEXT_RECIPE or config.get("refinement") != REFINEMENT_RECIPE:
            raise ValueError("Unsupported context reranker recipe")
    elif "event_context" in config or "refinement" in config:
        raise ValueError("Unexpected refinement in a score-only reranker")
    path = root / "reranker.skops"
    if sha256(path) != config["sha256"]:
        raise ValueError("Reranker checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError(f"Unsupported reranker objects: {sorted(unknown - TRUSTED_SKLEARN_TYPES)}")
    model = sio.load(path, trusted=sorted(unknown))
    expected = 60
    if context:
        signed = CONTEXT_RECIPE["refinement_inputs"]
        expected = signed + CONTEXT_RECIPE["context_inputs"]
        if (
            not isinstance(model, dict)
            or set(model) != {"ranker", "refinement"}
            or set(model["refinement"]) != set(COORDINATES)
        ):
            raise ValueError("Expected a ranker and four coordinate models")
        for regressor in model["refinement"].values():
            if (
                not isinstance(regressor, HistGradientBoostingRegressor)
                or list(regressor.feature_names_in_) != config["features"][:signed] + timing
            ):
                raise ValueError("Unexpected coordinate model or feature order")
    ranker = model["ranker"] if context else model
    if (
        not isinstance(ranker, HistGradientBoostingClassifier)
        or len(config["features"]) != expected
        or list(ranker.feature_names_in_) != config["features"]
    ):
        raise ValueError("Unexpected reranker model or feature order")
    if timing:
        model["contact_timing"] = True
    return model


def rerank(predictions, tracks, model, units=Units(), *, candidate_tracks=None, projection=None):
    """Rescore a complete scene, preserving the original score and all candidate IDs."""
    if projection is not None and not isinstance(model, dict):
        raise ValueError("Event projection requires an event context or contact timing reranker")
    if "triplet_action" in predictions or "small_parent_track_id" in predictions:
        raise ValueError("Rerank the original model predictions before combining triplets")
    if "projected_z" in predictions:
        raise ValueError("Rerank the original model predictions before projecting event positions")
    if "depth_shift_um" in predictions:
        raise ValueError("Rerank the original model predictions before aligning event depths")
    if isinstance(model, dict):
        from .extended_motion import extended_event_features

        if candidate_tracks is None:
            raise ValueError("The context reranker requires raw linked tracks (--candidate-tracks)")
        require_paired_tracks(tracks, candidate_tracks)
        if predictions.empty:
            predictions = predictions.assign(
                **{f"{key}_before_refinement": pd.Series(dtype=float) for key in COORDINATES},
                candidate_frame_unclipped=pd.Series(dtype=int),
            )
            result = rank_events(predictions, None, model["ranker"])
            return projection.from_motion(result, None, units) if projection is not None else result
        if projection is not None:
            projection.check_track_keys(predictions, candidate_tracks)
        timed = model.get("contact_timing", False)
        motion = extended_event_features(
            predictions, tracks, candidate_tracks, units, directional=True, contact_timing=timed
        )
        limits = (int(tracks.frame.min()), int(tracks.frame.max()))
        predictions = refine_events(
            predictions.reset_index(drop=True), motion, model["refinement"], frame_range=limits
        )
        # Build all classifier inputs from the fitted positions. Motion fits still
        # follow the original proposal order here, before the final sort.
        features = contextual_features(predictions, motion, units, contact_timing=timed)
        if projection is not None:
            predictions = projection.from_motion(predictions, motion, units)
        return rank_events(predictions, features, model["ranker"])
    if predictions.empty:
        return rank_events(predictions, None, model)
    return rank_events(predictions, event_features(predictions, tracks, units), model)


def rank_events(predictions, features, model, *, original_score="paper_score"):
    """Apply out-of-fold or deployment scores to events in feature-row order."""
    result = predictions.copy()
    if result.empty:
        return result.assign(**{original_score: pd.Series(dtype=float)}, review_rank=pd.Series(dtype=int))
    result[original_score] = result.score
    result["score"] = model.predict_proba(features)[:, 1]
    raw_frame = "candidate_frame_raw" if "candidate_frame_raw" in result else "candidate_frame"
    result = result.sort_values(
        ["score", raw_frame, *KEY_COLUMNS[:2]], ascending=[False, True, True, True], kind="stable"
    ).reset_index(drop=True)
    result["review_rank"] = np.arange(1, len(result) + 1)
    return result
