"""Optional event-level ranking from pre- and post-encounter motion.

Only the final ranking changes. The paper cascade and its saved models are
independent of this module. Fit from scene-wise out-of-fold predictions only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
import skops.io as sio
from threadpoolctl import threadpool_limits

from ._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ._core.windows import TrackIndex
from .config import DEVELOPMENT_SEEDS, KEY_COLUMNS, Units
from .io import read_table, require_columns, require_integer, sha256, write_json
from .models import TRUSTED_SKLEARN_TYPES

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


def train_reranker(root, output, cpu_threads=4):
    """Build a separate optional model. This function never reads terminal files."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty reranker directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    files = {}
    for seed in DEVELOPMENT_SEEDS:
        predictions, tracks, truth, hashes = development_scene(root, seed)
        files.update(hashes)
        parts.append((event_features(predictions, tracks), event_targets(predictions, truth)))
    with threadpool_limits(limits=cpu_threads):
        model = fit_ranker(parts)
    path = output / "reranker.skops"
    sio.dump(model, path)
    config = {
        "schema": _SCHEMA,
        "sklearn_version": sklearn.__version__,
        "training_scenes": list(DEVELOPMENT_SEEDS),
        "training_files": files,
        "events": sum(len(x) for x, y in parts),
        "matched": sum(int(y.sum()) for _, y in parts),
        "features": list(model.feature_names_in_),
        "parameters": _PARAMETERS,
        "sha256": sha256(path),
    }
    write_json(config, output / "reranker.json")
    return config


def load_reranker(directory):
    root = Path(directory)
    config = json.loads((root / "reranker.json").read_text())
    if config.get("schema") != _SCHEMA or config.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Incompatible RA3D reranker schema or scikit-learn version")
    path = root / "reranker.skops"
    if sha256(path) != config["sha256"]:
        raise ValueError("Reranker checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError(f"Unsupported reranker objects: {sorted(unknown - TRUSTED_SKLEARN_TYPES)}")
    model = sio.load(path, trusted=sorted(unknown))
    if (
        not isinstance(model, HistGradientBoostingClassifier)
        or list(model.feature_names_in_) != config["features"]
    ):
        raise ValueError("Unexpected reranker model or feature order")
    return model


def rerank(predictions, tracks, model, units=Units()):
    """Keep every event, raw key and corrected coordinate. Only scores and order change."""
    if predictions.empty:
        return predictions.assign(paper_score=pd.Series(dtype=float), review_rank=pd.Series(dtype=int))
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
