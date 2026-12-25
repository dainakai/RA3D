"""Combine independent triplet evidence with a ranked, physically calibrated RA3D run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import GEOMETRY_COLUMNS
from .io import read_table, require_columns, require_integer, require_unique, sha256
from .triplets import LAGS, TRIPLET_IDS

_COORDS = ["candidate_frame", *GEOMETRY_COLUMNS]
_PAIR_IDS = ["vanished_track_id", "survivor_track_id"]
_SUPPORT = 0.05
_LOCALIZE = 0.20
_FRAME = 5
_XY = 350.0
_Z = 2500.0


def read_base_run(directory, scene, units, raw_hash):
    """Require the input file used for candidate geometry in the original run."""
    root = Path(directory)
    run = json.loads((root / "run.json").read_text())
    if run.get("scene_id") != scene or run.get("units") != vars(units):
        raise ValueError("Base run has a different scene ID or acquisition units")
    if not raw_hash or run.get("candidate_tracks_sha256") != raw_hash:
        raise ValueError("Base run must use the same raw candidate track file")
    path = root / "predictions.parquet"
    digest = sha256(path)
    if "predictions_sha256" in run and run["predictions_sha256"] != digest:
        raise ValueError("Base prediction checksum differs from the run")
    table = read_table(path)
    if run.get("rows") != len(table):
        raise ValueError("Base run has a different prediction count")
    return table, {"run_sha256": sha256(root / "run.json"), "predictions_sha256": digest}


def _validate(table, ids, scene, calibration, units):
    require_columns(table, ["score", *GEOMETRY_COLUMNS], name="predictions", finite=True)
    require_integer(table, ["candidate_frame", "candidate_frame_raw", *ids], name="predictions")
    require_unique(table, ["candidate_id"], name="predictions")
    if table.candidate_id.isna().any() or not table.score.between(0, 1).all():
        raise ValueError("Every prediction requires a candidate ID and a score in [0, 1]")
    if len(table) and not any(key in table for key in ("scene_id", "synth_seed")):
        raise ValueError("Missing scene ID in predictions")
    for key in ("synth_seed", "scene_id"):
        if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
            raise ValueError("Predictions must come from the same scene")
    for key, expected in [
        ("measurement_first_plane_um", calibration.measurement_first_plane_um),
        ("event_origin_um", calibration.event_origin_um),
        ("projection_spacing_um", units.slice_spacing_um),
    ]:
        if key not in table or table[key].isna().any() or not table[key].eq(expected).all():
            raise ValueError(f"Use a calibrated run with matching {key}")


def _associate(base, triplets):
    """Assign at most one supporting child to the highest-scoring compatible base event."""
    points = base[_COORDS].to_numpy(float)
    queries = triplets[_COORDS].to_numpy(float)
    scale = [_FRAME, _XY, _XY, _Z]
    groups = cKDTree(points / scale).query_ball_point(
        queries / scale, 1.0 + 1e-10, p=np.inf, return_sorted=True
    )
    support = np.full(len(base), -1, dtype=np.int64)
    uncovered = np.ones(len(triplets), dtype=bool)
    for child, candidates in enumerate(groups):
        for row in candidates:
            dt, dx, dy, dz = points[row] - queries[child]
            if abs(dt) <= _FRAME and np.hypot(dx, dy) <= _XY and abs(dz) <= _Z:
                # A second child near the same proposal is neither independent support
                # nor a new event. Do not pass it down to a weaker nearby proposal.
                if support[row] < 0:
                    support[row] = child
                uncovered[child] = False
                break
    return support, uncovered


def check_base_weight(weight):
    """A positive exponent preserves the ordering of unsupported base detections."""
    if (
        isinstance(weight, (bool, np.bool_))
        or not isinstance(weight, (int, float, np.integer, np.floating))
        or not np.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError("Base weight must be a positive finite number")


def combine_triplets(base, triplets, *, scene_id, calibration, units, base_weight=1.0):
    """Fuse calibrated detections. Only the final ranking depends on base_weight."""
    check_base_weight(base_weight)
    if "triplet_action" in base or any(k in base for k in TRIPLET_IDS):
        raise ValueError("Use the original predictions before applying triplets")
    _validate(base, _PAIR_IDS, scene_id, calibration, units)
    _validate(triplets, TRIPLET_IDS, scene_id, calibration, units)
    if "identity_score" in triplets:
        require_columns(triplets, ["identity_score"], finite=True)
        if not triplets.identity_score.between(0, 1).all():
            raise ValueError("Triplet identity scores must be in [0, 1]")
    require_integer(triplets, ["parent_frame"])
    require_columns(triplets, ["method"], name="triplets")
    observed = triplets.candidate_frame
    if "child_frame" in triplets:
        require_integer(triplets, ["child_frame"])
        require_columns(
            triplets,
            ["child_" + key for key in GEOMETRY_COLUMNS] + ["offset_xy_weight", "exact_frame_score"],
            name="corrected triplets",
            finite=True,
        )
        observed = triplets.child_frame
        if (
            not observed.eq(triplets.candidate_frame_raw).all()
            or (triplets.candidate_frame <= triplets.parent_frame).any()
        ):
            raise ValueError("Inconsistent observed child or corrected contact time")
    if not (observed - triplets.parent_frame).isin(LAGS).all():
        raise ValueError("Invalid parent-to-child frame lag")
    if triplets.small_parent_track_id.eq(triplets.large_parent_track_id).any():
        raise ValueError("Expected two different parent tracks")
    if "triplet_action" in triplets or not triplets.method.eq("triplets").all():
        raise ValueError("Use standalone triplet predictions as the supporting events")
    result = base.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    children = (
        triplets.loc[triplets.score.ge(_SUPPORT)]
        .sort_values("score", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    support, uncovered = _associate(result, children)
    old = len(result)
    additions = np.flatnonzero(uncovered & children.score.ge(_LOCALIZE).to_numpy())
    for key in [*_COORDS, "score"]:
        result[key + "_before_triplets"] = result[key]
    for key in _PAIR_IDS:
        result[key] = result[key].astype("Int64")
    if len(additions):
        extra = children.iloc[additions].copy()
        if "synth_seed" in result:
            extra["synth_seed"] = scene_id
        result = pd.concat([result, extra.drop(columns=[*TRIPLET_IDS, "parent_frame"])], ignore_index=True)
    result["scene_id"] = scene_id
    require_unique(result, ["candidate_id"], name="combined predictions")
    indices = np.r_[support, additions]
    evidence = children.reindex(indices).reset_index(drop=True)
    for key in [*TRIPLET_IDS, "parent_frame"]:
        result[key] = children[key].astype("Int64").reindex(indices).reset_index(drop=True)
    result["triplet_frame"] = evidence.candidate_frame.astype("Int64")
    result["triplet_score"] = evidence.score
    for key in GEOMETRY_COLUMNS:
        result["triplet_" + key] = evidence[key]
    if "triplet_refined_z" in children or "child_frame" in children:
        # Preserve the child observation even for weak support or a replaced base position.
        for key in GEOMETRY_COLUMNS:
            result["child_" + key] = evidence["child_" + key]
    if "child_frame" in children:
        result["child_frame"] = children.child_frame.astype("Int64").reindex(indices).reset_index(drop=True)
        for key in ("offset_xy_weight", "exact_frame_score"):
            result[key] = evidence[key]
    if "identity_score" in children:
        result["identity_score"] = evidence.identity_score
    if "triplet_refined_z" in children:
        for key in ("triplet_refined_z", "triplet_refined_xy"):
            result[key] = evidence[key].astype("boolean")
    matched = np.flatnonzero(support >= 0)
    localized = matched[evidence.score.to_numpy()[matched] >= _LOCALIZE]
    # These scores share observations. The product is a ranking rule, not calibration.
    score = result.score.to_numpy(float, copy=True)
    # A smaller weight reduces the base contribution even for unmatched rows.
    # Only transform original proposals. An added child always keeps its own score.
    if base_weight != 1.0:
        # log1p/expm1 retain very small scores. The limit at score=1 is exactly 1.
        with np.errstate(divide="ignore", over="ignore"):
            score[:old] = -np.expm1(base_weight * np.log1p(-score[:old]))
    score[matched] = 1.0 - (1.0 - score[matched]) * (1.0 - evidence.score.to_numpy()[matched])
    result["score"] = score
    for key in _COORDS:
        result.loc[localized, key] = evidence[key].to_numpy()[localized]
    action = np.full(len(result), "original", dtype=object)
    action[matched] = "supported"
    action[localized] = "localized"
    action[old:] = "added"
    result["triplet_action"] = action
    result = result.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    result["review_rank"] = np.arange(1, len(result) + 1)
    return result, dict(
        # Preserve the original run metadata for the default rule.
        **({"base_weight": float(base_weight)} if base_weight != 1.0 else {}),
        original_rows=old,
        supported=len(matched),
        localized=len(localized),
        added=len(additions),
        support_threshold=_SUPPORT,
        localization_threshold=_LOCALIZE,
        frame_tolerance=_FRAME,
        xy_tolerance_um=_XY,
        z_tolerance_um=_Z,
    )
