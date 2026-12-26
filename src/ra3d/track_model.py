"""A CPU collision detector for trajectories alone, with a dedicated correction and ranking model."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from ._core.policy import temporal_mode_predictions
from ._core.ranking import percentile_score
from ._core.residual import TARGETS, correct_predictions
from .cascade import _positive_scores, describe_events, selected_gate
from .config import (
    DEVELOPMENT_SEEDS,
    GEOMETRY_COLUMNS,
    KEY_COLUMNS,
    STAGE1_FEATURES,
    SHORT_HGB_PARAMS,
    STATIC_FEATURES,
    Units,
    paper_recipe,
)
from .contact_timing import TIMING_RECIPE, timing_columns
from .event_context import CONTEXT_RECIPE, contextual_features
from .event_projection import EventProjection
from .extended_motion import extended_event_features, stabilize_depth_features
from .features import generate_candidates, static_features, validate_candidates
from .io import read_table, require_columns, require_integer, sha256, write_json, write_table
from .rank_reference import RankReference
from .refinement import COORDINATES, REFINEMENT_RECIPE, fit_refinement, refine_events
from .rerank import (
    cross_fit_refinement,
    development_metrics,
    event_features,
    event_targets,
    fit_ranker,
    rank_events,
    ranker_folds,
)
from .tracks import (
    _validate_tracks,
    read_track_input,
    read_tracks,
    require_paired_tracks,
    write_review_tracks,
)
from .trajectory_export import for_device, load_export
from .tree_acceleration import tree_accelerator

_SCHEMA = "ra3d.trajectory.v1"
_EXTENDED_SCHEMA = "ra3d.trajectory.v2"
_FAST_SCHEMA = "ra3d.trajectory.v3"
_REFINED_SCHEMA = "ra3d.trajectory.v4"
_CONTEXT_SCHEMA = "ra3d.trajectory.v5"
_TIMING_SCHEMA = "ra3d.trajectory.v6"
_CONTEXT_SCHEMAS = (_CONTEXT_SCHEMA, _TIMING_SCHEMA)
_REFINEMENT_SCHEMAS = (_REFINED_SCHEMA, *_CONTEXT_SCHEMAS)
_FAST_SCREEN = {"top_fraction": 0.2, "window_frames": 5}


def _uses_extended_motion(config):
    return config.get("schema") in (_EXTENDED_SCHEMA, *_REFINEMENT_SCHEMAS) or (
        config.get("schema") == _FAST_SCHEMA and config["extended_motion"]
    )


def fast_screen_mask(candidates):
    """Keep strong first-stage rows and the best row of each ordered pair in each five-frame bin."""
    require_integer(candidates, KEY_COLUMNS, name="candidates")
    require_columns(candidates, ["stage1_score"], name="candidates", finite=True)
    score = candidates.stage1_score.to_numpy(float)
    if np.any((score < 0) | (score > 1)):
        raise ValueError("First-stage probabilities must be in [0, 1]")
    frame = candidates.candidate_frame.to_numpy(np.int64)
    # Stable ties prefer the earlier frame, then the original row position.
    order = np.lexsort((frame, -score))
    pairs = candidates[KEY_COLUMNS[:2]].iloc[order].copy()
    pairs["bin"] = frame[order] // _FAST_SCREEN["window_frames"]
    keep = np.empty(len(candidates), dtype=bool)
    keep[order] = ~pairs.duplicated().to_numpy()
    keep[order[: math.ceil(len(order) * _FAST_SCREEN["top_fraction"])]] = True
    return keep


def _screen_rows(wide, scores, fraction, *, fast):
    """Select positions from the validated candidate pool without storing unused ranks."""
    if not 0 <= fraction <= 1:
        raise ValueError("Outside fraction must be between 0 and 1")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(wide),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected one finite first-stage probability in [0, 1] per candidate")
    keep = selected_gate(wide).copy()
    outside = np.flatnonzero(~keep)
    count = math.ceil(fraction * len(outside))
    if count == len(outside):
        keep[:] = True
    elif count:
        # Only ties at the cutoff need the full shortlist's frame and ID ordering.
        values = scores[outside]
        k = len(values) - count
        cutoff = np.partition(values, k)[k]
        above = values > cutoff
        keep[outside[above]] = True
        tied = outside[values == cutoff]
        needed = count - int(above.sum())
        if needed < len(tied):
            order = np.lexsort(
                (
                    wide.survivor_track_id.to_numpy()[tied],
                    wide.vanished_track_id.to_numpy()[tied],
                    wide.candidate_frame.to_numpy()[tied],
                )
            )
            tied = tied[order[:needed]]
        keep[tied] = True
    rows = np.flatnonzero(keep)
    size = len(rows)
    if fast:
        keys = wide[KEY_COLUMNS].iloc[rows].copy()
        keys["stage1_score"] = scores[rows]
        rows = rows[fast_screen_mask(keys)]
    return rows, size


def track_proposals(static, residuals, policy, scene_id, *, native=False):
    """Collapse frame-level static scores before fitting or applying the event model."""
    validate_candidates(static)
    require_columns(static, STATIC_FEATURES)
    require_columns(static, ["static_score"], finite=True)
    if not static.static_score.between(0, 1).all():
        raise ValueError("Static probabilities must be in [0, 1]")
    data = static.reset_index(drop=True)
    base = data.static_score.to_numpy(float)
    view = data[KEY_COLUMNS + GEOMETRY_COLUMNS].assign(static_percentile=percentile_score(base))
    selected, audit = temporal_mode_predictions(
        view,
        seed=scene_id,
        method="uncorrected_score",
        config={**policy, "score_column": "static_percentile"},
        native=native,
    )
    p = correct_predictions(
        selected, data, residuals, source_method="uncorrected_score", method="score", features=STATIC_FEATURES
    )
    return describe_events(p, data, base, scene_id), audit


def _report_folds(events, parts, truths):
    held = ranker_folds(events, parts)
    return {
        "static": development_metrics(events, truths, strict=False),
        "trajectory": development_metrics(held, truths, strict=True),
    }


def _trajectory_training_scenes(info):
    """Validate the same scene exclusions for fitting and for the optional rank reference."""
    if not info.get("trajectory_only"):
        raise ValueError("Use prepare-training --trajectory-only before fitting this model")
    seeds = tuple(info["training_scenes"])
    if (
        any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) < 3
        or len(set(seeds)) != len(seeds)
        or set(seeds).intersection(info["validation_scenes"])
    ):
        raise ValueError("Expected distinct training scenes separate from validation")
    for seed in seeds:
        spec = info["scenes"][str(seed)]
        if spec["split"] != "train" or any(
            set(spec[key]) != set(seeds) - {seed}
            for key in ("stage1_training_scenes", "static_training_scenes")
        ):
            raise ValueError(f"Expected out-of-fold scores for training scene {seed}")
    return seeds


def train_track_model(
    root,
    output,
    *,
    cpu_threads=4,
    validate=False,
    progress=None,
    prepared=False,
    extended_motion=False,
    fast_screen=False,
    refine_coordinates=False,
    event_context=False,
    contact_timing=False,
):
    """Fit the CPU detector from cached training predictions or released development scores."""
    import skops.io as sio

    from .models import load_model
    from .training import fit_residuals, fit_classifier
    from .workflow import _geometry_tracks

    event_context = event_context or contact_timing
    refine_coordinates = refine_coordinates or event_context
    extended_motion = extended_motion or refine_coordinates
    root, output = Path(root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty model directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    screening_parameters = None
    if prepared:
        info = json.loads((root / "prepared.json").read_text())
        seeds = _trajectory_training_scenes(info)
        if "screening_parameters" in info:
            if info["screening_parameters"] != SHORT_HGB_PARAMS:
                raise ValueError("Unsupported trajectory screening parameters in the prepared project")
            screening_parameters = SHORT_HGB_PARAMS
        for seed in seeds:
            spec = info["scenes"][str(seed)]
            if extended_motion and (
                not spec.get("separate_candidate_tracks")
                or not (root / f"train/scene{seed}/candidate_tracks.parquet").is_file()
            ):
                raise ValueError(
                    f"Extended motion requires candidate_tracks for scene {seed}. Run prepare-training --trajectory-only with raw linked tracks."
                )
        units = {s: Units(**info["scenes"][str(s)]["units"]) for s in seeds}
        hashes = {"prepared.json": sha256(root / "prepared.json")}
        recipe = paper_recipe()
    else:
        base = load_model(root / "models/paper")
        recipe = base["recipe"]
        seeds = DEVELOPMENT_SEEDS
        units = {s: Units() for s in seeds}
        hashes = {"models/paper/model.json": sha256(root / "models/paper/model.json")}
    positives, truths, parts, events = {}, {}, {}, {}
    counts = {}
    frame_ranges = {}

    def source(rel):
        path = root / rel
        hashes[rel] = sha256(path)
        return path

    def training_path(seed, name):
        if prepared:
            return source(f"train/scene{seed}/{name}.parquet")
        paths = {
            "truth": f"labels/train/seed{seed}/collision_events.parquet",
            "tracks": f"tracking/train/seed{seed}/smoothedtrajs.parquet",
            "candidate_tracks": f"tracking/train/seed{seed}/trajectory3d.parquet",
            "static": f"features/train/seed{seed}/static77.parquet",
            "static_scored": f"features/train/seed{seed}/static_scored.parquet",
        }
        return source(paths[name])

    for seed in seeds:
        truths[seed] = read_table(training_path(seed, "truth"))
        positives[seed] = pd.read_parquet(
            training_path(seed, "static"),
            filters=[("identity_training_selected", "=", True)],
        )
        if positives[seed].empty:
            raise ValueError(f"No positive training examples in scene {seed}")

    def fit_offsets(seeds):
        return fit_residuals(positives, truths, seeds, recipe["residual_model"], features=STATIC_FEATURES)

    with threadpool_limits(limits=cpu_threads):
        for seed in seeds:
            static = read_table(training_path(seed, "static_scored"))
            tracks = read_tracks(training_path(seed, "tracks"))
            if refine_coordinates:
                frame_ranges[seed] = (int(tracks.frame.min()), int(tracks.frame.max()))
            if "synth_seed" in static and not static.synth_seed.eq(seed).all():
                raise ValueError(f"Unexpected scene ID for static scores in {seed}")
            if fast_screen:
                # Screen and offset fits still use all training examples. The
                # final event classifier sees the same selection as inference.
                keep = fast_screen_mask(static)
                counts[seed] = {"shortlist": len(static), "static": int(keep.sum())}
                static = static.loc[keep].reset_index(drop=True)
            residuals = fit_offsets([s for s in seeds if s != seed])
            p, _ = track_proposals(static, residuals, recipe["source_policy"], seed)
            if extended_motion:
                raw = _geometry_tracks(tracks, training_path(seed, "candidate_tracks"))
                features = extended_event_features(
                    p, tracks, raw, units[seed], directional=refine_coordinates, contact_timing=contact_timing
                )
                del raw
            else:
                features = event_features(p, tracks, units[seed])
            parts[seed] = features, None if refine_coordinates else event_targets(p, truths[seed])
            events[seed] = p
            if progress:
                progress({"stage": "track_model", "held_out": seed, "proposals": len(p)})
            del static, tracks
        if refine_coordinates:
            events, parts, examples = cross_fit_refinement(
                events,
                parts,
                truths,
                frame_ranges,
                units,
                event_context=event_context,
                contact_timing=contact_timing,
                progress=progress,
            )
        audit = _report_folds(events, parts, truths) if validate else None
        if prepared:
            base = {}
            for stage, columns in (("stage1", STAGE1_FEATURES), ("static", STATIC_FEATURES)):
                model, fit = fit_classifier(
                    (read_table(training_path(s, stage)) for s in seeds),
                    columns,
                    parameters=screening_parameters,
                )
                base[f"{stage}_model"] = model
                if progress:
                    progress({"stage": f"fit_{stage}", **fit})
        models = {
            "screen": base["stage1_model"],
            "static": base["static_model"],
            "offsets": fit_offsets(seeds),
            "ranker": fit_ranker(list(parts.values())),
        }
        if refine_coordinates:
            models["refinement"] = fit_refinement(examples, seeds)
    path = output / "trajectory.skops"
    sio.dump(models, path)
    metadata = {
        "schema": _EXTENDED_SCHEMA if extended_motion else _SCHEMA,
        "sklearn_version": sklearn.__version__,
        "sha256": sha256(path),
        "training_scenes": list(seeds),
        "source": "prepared" if prepared else "release",
        "training_files": hashes,
        "policy": recipe["source_policy"],
        "outside_fraction": recipe["outside_fraction"],
        "features": list(models["ranker"].feature_names_in_),
        "events": sum(len(x) for x, y in parts.values()),
        "matched": sum(int(y.sum()) for x, y in parts.values()),
        (
            "development_conditional_on_prepared_static_scores"
            if prepared
            else "development_conditional_on_released_static_scores"
        ): audit,
    }
    if screening_parameters:
        metadata["screening_parameters"] = dict(screening_parameters)
    if fast_screen:
        metadata.update(
            schema=_FAST_SCHEMA,
            fast_screen=dict(_FAST_SCREEN),
            extended_motion=extended_motion,
            candidate_counts=counts,
        )
    if refine_coordinates:
        metadata.update(
            schema=_REFINED_SCHEMA,
            refinement=REFINEMENT_RECIPE,
            extended_motion=True,
            fast_screen=dict(_FAST_SCREEN) if fast_screen else None,
        )
    if event_context:
        metadata.update(schema=_CONTEXT_SCHEMA, event_context=CONTEXT_RECIPE)
    if contact_timing:
        metadata.update(schema=_TIMING_SCHEMA, contact_timing=TIMING_RECIPE)
    write_json(metadata, output / "trajectory.json")
    return metadata


def load_track_model(directory):
    models, config, _ = _load_track_model(directory)
    return models, config


def _load_track_model(directory):
    directory = Path(directory)
    source = (directory / "trajectory.json").read_bytes()
    config = json.loads(source)
    path = directory / "trajectory.skops"
    if (
        config.get("schema") not in (_SCHEMA, _EXTENDED_SCHEMA, _FAST_SCHEMA, *_REFINEMENT_SCHEMAS)
        or config.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError("Incompatible RA3D trajectory schema or scikit-learn version")
    refined = config["schema"] in _REFINEMENT_SCHEMAS
    if refined:
        if (
            config.get("refinement") != REFINEMENT_RECIPE
            or config.get("extended_motion") is not True
            or "fast_screen" not in config
            or config["fast_screen"] not in (None, _FAST_SCREEN)
        ):
            raise ValueError("Unsupported event refinement recipe")
    elif "refinement" in config:
        raise ValueError("Unexpected refinement in a legacy trajectory model")
    elif config["schema"] == _FAST_SCHEMA:
        if config.get("fast_screen") != _FAST_SCREEN or not isinstance(config.get("extended_motion"), bool):
            raise ValueError("Unsupported trajectory screening recipe")
    elif "fast_screen" in config or "extended_motion" in config:
        raise ValueError("Unexpected screening options in a legacy trajectory model")
    expected = 300 if refined else (181 if _uses_extended_motion(config) else 60)
    timing = timing_columns(config, enabled=config["schema"] == _TIMING_SCHEMA)
    if config["schema"] in _CONTEXT_SCHEMAS:
        if config.get("event_context") != CONTEXT_RECIPE:
            raise ValueError("Unsupported event context recipe")
        expected += CONTEXT_RECIPE["context_inputs"]
    elif "event_context" in config:
        raise ValueError("Unexpected event context in a legacy trajectory model")
    if "screening_parameters" in config and (
        config.get("source") != "prepared" or config["screening_parameters"] != SHORT_HGB_PARAMS
    ):
        raise ValueError("Unsupported trajectory screening parameters")
    if len(config["features"]) != expected:
        raise ValueError("Trajectory model features do not match the selected motion recipe")
    if (directory / "deployment.json").exists() or (directory / "trees.safetensors").exists():
        models, deployment = load_export(directory, config, hashlib.sha256(source).hexdigest())
        return models, config, deployment
    import skops.io as sio

    from .models import TRUSTED_SKLEARN_TYPES

    if sha256(path) != config["sha256"]:
        raise ValueError("Trajectory model checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError(f"Unsupported trajectory model objects: {sorted(unknown - TRUSTED_SKLEARN_TYPES)}")
    models = sio.load(path, trusted=sorted(unknown))
    if "screening_parameters" in config:
        for key in ("screen", "static"):
            trained = models[key].get_params()
            if any(trained.get(name) != value for name, value in SHORT_HGB_PARAMS.items()):
                raise ValueError("Screening parameters do not match fitted tree models")
    pairs = [
        (models["screen"], STAGE1_FEATURES),
        (models["static"], STATIC_FEATURES),
        (models["ranker"], config["features"]),
        *((models["offsets"][k], STATIC_FEATURES) for k in TARGETS),
    ]
    if refined:
        if set(models.get("refinement", {})) != set(COORDINATES):
            raise ValueError("Expected four event refinement regressors")
        motion = config["features"][: CONTEXT_RECIPE["refinement_inputs"]] + timing
        pairs.extend((models["refinement"][k], motion) for k in COORDINATES)
    if any(list(model.feature_names_in_) != names for model, names in pairs):
        raise ValueError("Trajectory model feature order mismatch")
    return models, config, None


def _screen_matrix(frame, columns):
    """Select generated numeric features once, mapping unbounded catch times to missing values."""
    data = frame[columns].to_numpy(dtype=np.float64, copy=True)
    data[np.isinf(data)] = np.nan
    return pd.DataFrame(data, index=frame.index, columns=columns, copy=False)


def predict_tracks(
    geometry,
    tracks,
    models,
    config,
    *,
    scene_id=0,
    units=Units(),
    progress=None,
    accelerator=None,
    projection: EventProjection | None = None,
    workers=1,
    rank_reference: RankReference | None = None,
    stable_depth_features=False,
):
    """Score an entire scene in memory. No frames or image features are read."""
    if stable_depth_features and config.get("schema") != _TIMING_SCHEMA:
        raise ValueError("Stable depth features require a v6 trajectory model")
    if projection is not None and config.get("schema") not in _REFINEMENT_SCHEMAS:
        raise ValueError("Event projection requires a model fitted with coordinate refinement")
    native = getattr(accelerator, "device", None) == "native"
    wide = generate_candidates(geometry, units, screen_only=True, native_workers=workers if native else 0)
    audit = {"wide": len(wide)}
    if rank_reference is not None:
        audit["rank_reference"] = rank_reference.audit()
    if wide.empty:
        if stable_depth_features:
            audit["stable_depth_features"] = stabilize_depth_features(pd.DataFrame())
        names = (
            KEY_COLUMNS
            + GEOMETRY_COLUMNS
            + ["candidate_id", "candidate_frame_raw", "score", "proposal_score", "review_rank"]
        )
        if config.get("schema") in _REFINEMENT_SCHEMAS:
            names += [f"{key}_before_refinement" for key in COORDINATES] + ["candidate_frame_unclipped"]
            audit["clipped_event_times"] = 0
        if config.get("fast_screen"):
            audit["shortlist"] = 0
        empty = pd.DataFrame(columns=names)
        if projection is not None:
            empty = projection.from_motion(empty, None, units)
        return empty, {**audit, "static": 0, "events": 0}
    models = for_device(models, accelerator)
    score = _positive_scores(models["screen"], _screen_matrix(wide, STAGE1_FEATURES), accelerator=accelerator)
    fast = bool(config.get("fast_screen"))
    rows, size = _screen_rows(wide, score, config["outside_fraction"], fast=fast)
    if fast:
        audit["shortlist"] = size
    short = wide.iloc[rows].reset_index(drop=True)
    del wide, rows, score
    static = static_features(short, tracks, units=units, progress=progress, workers=workers)
    del short
    audit["static"] = len(static)
    static["static_score"] = _positive_scores(
        models["static"], _screen_matrix(static, STATIC_FEATURES), accelerator=accelerator
    )
    p, audit["policy"] = track_proposals(static, models["offsets"], config["policy"], scene_id, native=native)
    del static
    if rank_reference is not None:
        p = rank_reference.rescore(p, config["policy"])
    refined = config.get("schema") in _REFINEMENT_SCHEMAS
    timed = config.get("schema") == _TIMING_SCHEMA
    features = (
        extended_event_features(
            p,
            tracks,
            geometry,
            units,
            directional=refined,
            contact_timing=timed,
            workers=workers,
            native_motion=native,
        )
        if _uses_extended_motion(config)
        else event_features(p, tracks, units)
    )
    if stable_depth_features:
        audit["stable_depth_features"] = stabilize_depth_features(features)
    if refined:
        limits = (int(tracks.frame.min()), int(tracks.frame.max()))
        p = refine_events(p, features, models["refinement"], frame_range=limits)
        audit["clipped_event_times"] = int(p.candidate_frame.ne(p.candidate_frame_unclipped).sum())
    if config.get("schema") in _CONTEXT_SCHEMAS:
        features = contextual_features(p, features, units, contact_timing=timed)
    if projection is not None:
        # Freeze all ranking inputs before changing any exported positions.
        p = projection.from_motion(p, features, units)
    result = rank_events(p, features, models["ranker"], original_score="proposal_score")
    result["method"] = "trajectory"
    audit["events"] = len(result)
    return result, audit


class TrackDetector:
    """Load one trajectory model and reuse it across independent acquisitions."""

    def __init__(self, directory, *, rank_reference=None):
        manifest = Path(directory) / "trajectory.json"
        self.model_sha256 = sha256(manifest)
        self.models, self.config, self.deployment = _load_track_model(directory)
        if sha256(manifest) != self.model_sha256:
            raise ValueError("Trajectory model changed while it was being loaded")
        self.rank_reference = (
            RankReference.read(rank_reference, self.model_sha256, self.config)
            if rank_reference is not None
            else None
        )

    def predict(
        self,
        tracks,
        *,
        candidate_tracks=None,
        units=Units(),
        scene_id=0,
        cpu_threads=4,
        progress=None,
        tree_device="cpu",
        projection: EventProjection | None = None,
        stable_depth_features=False,
    ):
        """Return a prediction table and per-scene report without writing any files."""
        return _run_tracks(
            tracks,
            self,
            None,
            candidate_tracks=candidate_tracks,
            units=units,
            scene_id=scene_id,
            cpu_threads=cpu_threads,
            progress=progress,
            tree_device=tree_device,
            compact=False,
            projection=projection,
            rank_reference=None,
            stable_depth_features=stable_depth_features,
        )


def infer_tracks(
    tracks,
    model,
    output,
    *,
    candidate_tracks=None,
    units=Units(),
    scene_id=0,
    cpu_threads=4,
    progress=None,
    tree_device="cpu",
    compact=False,
    projection: EventProjection | None = None,
    rank_reference=None,
    normalization=None,
    stable_depth_features=False,
):
    """Write one acquisition, using either a model directory or a loaded TrackDetector."""
    _, report = _run_tracks(
        tracks,
        model,
        Path(output),
        candidate_tracks=candidate_tracks,
        units=units,
        scene_id=scene_id,
        cpu_threads=cpu_threads,
        progress=progress,
        tree_device=tree_device,
        compact=compact,
        projection=projection,
        rank_reference=rank_reference,
        normalization=normalization,
        stable_depth_features=stable_depth_features,
    )
    return report


def _run_tracks(
    tracks,
    model,
    output,
    *,
    candidate_tracks,
    units,
    scene_id,
    cpu_threads,
    progress,
    tree_device,
    compact,
    projection,
    rank_reference,
    normalization=None,
    stable_depth_features=False,
):
    def read(source):
        return _validate_tracks(source) if isinstance(source, pd.DataFrame) else read_tracks(source)

    def digest(source):
        if source is None or isinstance(source, pd.DataFrame) or not Path(source).is_file():
            return None
        return sha256(source)

    start = perf_counter()
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    if output is not None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    accelerator = tree_accelerator(tree_device)
    with threadpool_limits(limits=cpu_threads):
        cached = isinstance(model, TrackDetector)
        if cached and rank_reference is not None:
            raise ValueError("Set rank_reference when constructing a reusable TrackDetector")
        detector = model if cached else TrackDetector(model, rank_reference=rank_reference)
        if _uses_extended_motion(detector.config) and candidate_tracks is None:
            raise ValueError(
                "This extended motion model requires --candidate-tracks with raw linked trajectories"
            )
        input_hash = digest(tracks)
        candidate_hash = digest(candidate_tracks)
        if isinstance(tracks, pd.DataFrame):
            table, unchanged = _validate_tracks(tracks), None
        else:
            table, unchanged = read_track_input(tracks)
        geometry = table
        if candidate_tracks is not None:
            geometry = read(candidate_tracks)
            require_paired_tracks(table, geometry)
        before = perf_counter()
        predictions, audit = predict_tracks(
            geometry,
            table,
            detector.models,
            detector.config,
            scene_id=scene_id,
            units=units,
            progress=progress,
            accelerator=accelerator,
            projection=projection,
            workers=cpu_threads,
            rank_reference=detector.rank_reference,
            stable_depth_features=stable_depth_features,
        )
        compute_time = perf_counter() - before
    if "screening_parameters" in detector.config:
        audit["screening_parameters"] = dict(detector.config["screening_parameters"])
    if projection is not None:
        audit["projection"] = projection.audit(predictions)
    if accelerator is not None:
        audit["tree_acceleration"] = accelerator.audit()
    if output is not None:
        if not compact:
            write_review_tracks(
                table, output / "tracks.parquet", unchanged=unchanged, input_sha256=input_hash
            )
            write_table(predictions, output / "predictions.csv")
        write_table(predictions, output / "predictions.parquet")
    record = {
        "method": "trajectory",
        "units": vars(units),
        "scene_id": scene_id,
        "model_sha256": detector.model_sha256,
        "model_schema": detector.config["schema"],
        "preloaded_model": cached,
        "output_mode": "memory" if output is None else "compact" if compact else "review",
        "candidate_track_source": "separate_input" if candidate_tracks is not None else "feature_tracks",
        "input_tracks_sha256": input_hash,
        "candidate_tracks_sha256": candidate_hash,
        "rows": len(predictions),
        "audit": audit,
        "compute_seconds": compute_time,
        "elapsed_seconds": perf_counter() - start,
    }
    if detector.deployment is not None:
        record["deployment"] = detector.deployment
    if normalization is not None:
        record["normalization"] = normalization
    if output is not None:
        record["predictions_sha256"] = sha256(output / "predictions.parquet")
        write_json(record, output / "run.json")
    return predictions, record
