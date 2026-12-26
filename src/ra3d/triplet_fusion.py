"""Combine independent triplet evidence with a ranked, physically calibrated RA3D run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import GEOMETRY_COLUMNS
from .io import read_table, require_columns, require_integer, require_unique, sha256
from .triplet_onset import ONSET_COLUMNS, validate_onset
from .triplet_support import SUGGESTED, validate_suggestions
from .triplets import LAGS, TRIPLET_IDS

_COORDS = ["candidate_frame", *GEOMETRY_COLUMNS]
_PAIR_IDS = ["vanished_track_id", "survivor_track_id"]
_SUPPORT = 0.05
_LOCALIZE = 0.20
_FRAME = 5
_XY = 350.0
_Z = 2500.0
_FUSION_WINDOW = (_FRAME, _XY, _Z)
_CONTACT_WINDOW = (7, 350.0, 2000.0)
_PAIR_LIMIT = 1_000_000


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


def _weighted(scores, weight):
    if weight == 1.0:
        return scores.copy()
    # Retain very small values and take the exact limit at score=1.
    with np.errstate(divide="ignore", over="ignore"):
        return -np.expm1(weight * np.log1p(-scores))


def _within(delta, window=_FUSION_WINDOW):
    frame, xy, depth = window
    dt, dx, dy, dz = delta.T
    return (abs(dt) <= frame) & (np.hypot(dx, dy) <= xy) & (abs(dz) <= depth)


def _nearby_pairs(points, window=_FUSION_WINDOW):
    """Return each neighboring pair once, or request bounded batches for dense input."""
    frame, xy, depth = window
    scaled = points / [frame, xy, xy, depth]
    # The squared contributions of time, XY together and Z are each at most one.
    # Include rounding slack for large absolute coordinates, then test in physical units.
    radius = np.sqrt(3.0) + max(1e-10, 8 * np.spacing(np.max(np.abs(scaled), initial=0.0)))
    if radius >= 2:
        return None
    tree = cKDTree(scaled)
    n = len(points)
    if n * (n - 1) > 2 * _PAIR_LIMIT:
        # Any two points in range must share or adjoin a cell in the time/Z grid.
        # Each cell has at most nine possible partners including itself. Since
        # 2ab <= a² + b², nine times the sum of squared occupancies bounds the
        # ordered pairs including self. Count exactly only if the bound is too high.
        time, z = np.floor(scaled[:, [0, 3]] / 2).T
        _, counts = np.unique(time + 1j * z, return_counts=True)
        limit = 2 * _PAIR_LIMIT + n
        if 9 * np.square(counts, dtype=float).sum() > limit and tree.count_neighbors(tree, radius) > limit:
            return None
    i, j = tree.query_pairs(radius, output_type="ndarray").T
    valid = _within(points[i] - points[j], window)
    return i[valid], j[valid]


def _rivals(pairs, scores):
    """Highest priority within each neighborhood including self. Earlier rows win ties."""
    i, j = pairs  # query_pairs guarantees i < j.
    first = scores[i] >= scores[j]
    winner, other = np.where(first, i, j), np.where(first, j, i)
    highest = scores.copy()
    np.maximum.at(highest, other, scores[winner])
    rivals = np.where(highest == scores, np.arange(len(scores)), len(scores))
    top = scores[winner] == highest[other]
    np.minimum.at(rivals, other[top], winner[top])
    return rivals


def _strongest(points, scores, queries, window=_FUSION_WINDOW):
    """Best row inside each closed cylinder, breaking ties by the earlier input row."""
    n = len(points)
    best = np.full(len(queries), n, dtype=np.int64)
    if not n or not len(queries):
        return best
    frame, xy, depth = window
    scale = [frame, xy, xy, depth]
    tree = cKDTree(points / scale)
    # Bound the size of a single neighbour list batch even for coincident proposals.
    batch = min(4096, max(1, _PAIR_LIMIT // n))
    for offset in range(0, len(queries), batch):
        block = queries[offset : offset + batch]
        hits = tree.query_ball_point(block / scale, 1.0 + 1e-10, p=np.inf, return_sorted=False)
        i = np.repeat(np.arange(len(block)), list(map(len, hits)))
        if not len(i):
            continue
        j = np.concatenate(hits).astype(np.int64, copy=False)
        valid = _within(block[i] - points[j], window)
        i, j = i[valid], j[valid]
        highest = np.zeros(len(block))
        np.maximum.at(highest, i, scores[j])
        top = scores[j] == highest[i]
        np.minimum.at(best, offset + i[top], j[top])
    return best


def _downrank_duplicates(events):
    """Compare final contacts once. Keep every row, including alternate explanations."""
    points = events[_COORDS].to_numpy(float)
    scores = events.score.to_numpy(float)
    pairs = _nearby_pairs(points, _CONTACT_WINDOW)
    rivals = _strongest(points, scores, points, _CONTACT_WINDOW) if pairs is None else _rivals(pairs, scores)
    beaten = rivals != np.arange(len(events))
    penalty = np.where(beaten, scores[rivals], 0.0)
    result = events.copy()
    result["rank_before_competition"] = events.review_rank
    result["score_before_competition"] = scores
    result["competing_candidate_id"] = np.where(beaten, events.candidate_id.to_numpy()[rivals], None)
    result["competing_score"] = penalty
    # The strongest nearby score comes from the original ordering even when
    # that neighbor has a stronger competitor of its own.
    updated = scores * np.sqrt(1.0 - penalty)
    result["score"] = updated
    result = result.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    result["review_rank"] = np.arange(1, len(result) + 1)
    frame, xy, depth = _CONTACT_WINDOW
    return result, dict(
        downranked=int((updated < scores).sum()),
        frame_tolerance=frame,
        xy_tolerance_um=xy,
        z_tolerance_um=depth,
        exponent=0.5,
    )


def restore_triplet_order(events):
    """Recover the standalone ranking before --downrank-duplicates, including tie order."""
    columns = [
        "rank_before_competition",
        "score_before_competition",
        "competing_candidate_id",
        "competing_score",
    ]
    require_columns(events, columns, name="duplicate ranking")
    rows = events.sort_values("rank_before_competition").reset_index(drop=True)
    if not np.array_equal(rows.rank_before_competition, np.arange(1, len(rows) + 1)):
        raise ValueError("Expected a complete triplet ranking")
    rows["score"] = rows.score_before_competition
    rows["review_rank"] = rows.rank_before_competition
    return rows.drop(columns=columns)


def _keep_alternatives(base, children, scene, weight):
    """Retain each location. Reduce duplicate scores in one simultaneous pass."""
    n, m = len(base), len(children)
    for key in [*_COORDS, "score"]:
        base[key + "_before_triplets"] = base[key]
    for key in _PAIR_IDS:
        base[key] = base[key].astype("Int64")
    for key in [*TRIPLET_IDS, "parent_frame", "child_frame", "prior_contact_frame"]:
        if key in children:
            children[key] = children[key].astype("Int64")
    children["triplet_frame"] = children.candidate_frame.astype("Int64")
    for key in ["score", *GEOMETRY_COLUMNS]:
        children["triplet_" + key] = children[key]
    if "synth_seed" in base:
        children["synth_seed"] = scene
    result = pd.concat([base, children], ignore_index=True)
    result["scene_id"] = scene
    result["triplet_action"] = np.where(np.arange(n + m) < n, "original", "added")
    result["candidate_id"] = result.candidate_id.astype(str)
    require_unique(result, ["candidate_id"], name="combined predictions")
    points = result[_COORDS].to_numpy(float)
    raw = result.score.to_numpy(float)
    pairs = _nearby_pairs(points)
    if pairs is None:
        source = _strongest(points[:n], raw[:n], points[n:])
    else:
        # Base rows precede children and are already in descending raw score order.
        i, j = pairs
        cross = (i < n) & (j >= n)
        source = np.full(m, n, dtype=np.int64)
        np.minimum.at(source, j[cross] - n, i[cross])
    p = _weighted(raw[:n], weight)
    support = np.r_[p, 0.0][source]
    q = raw[n:]
    joint = q + (1 - q) * support
    # A strong base neighbour alone cannot give a zero-score child a high priority.
    boosted = np.where(joint == q, q, np.sqrt(q) * np.sqrt(joint))
    initial = np.r_[p, boosted]
    # Include self in the search. Each local maximum keeps its full initial score.
    # Use initial scores throughout so that results are independent of batch size.
    rival = _strongest(points, initial, points) if pairs is None else _rivals(pairs, initial)
    beaten = rival != np.arange(len(result))
    penalty = np.where(beaten, initial[rival], 0.0)
    ids = result.candidate_id
    result["supporting_base_id"] = ids.iloc[:n].reindex(np.r_[np.full(n, n), source]).reset_index(drop=True)
    result["score_before_competition"] = initial
    result["competing_candidate_id"] = ids.iloc[rival].reset_index(drop=True).where(beaten)
    result["competing_score"] = penalty
    result["score"] = initial * (1 - penalty)
    result = result.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    result["review_rank"] = np.arange(1, len(result) + 1)
    return result, dict(
        keep_alternatives=True,
        base_weight=float(weight),
        original_rows=n,
        added=m,
        localized=0,
        supported_children=int((source < n).sum()),
        downranked=int((penalty * initial > 0).sum()),
        frame_tolerance=_FRAME,
        xy_tolerance_um=_XY,
        z_tolerance_um=_Z,
    )


def combine_triplets(
    base, triplets, *, scene_id, calibration, units, base_weight=1.0, keep_alternatives=False
):
    """Fuse calibrated detections or rank both sets of locations without moving them."""
    check_base_weight(base_weight)
    if "score_before_competition" in triplets:
        raise ValueError("Use triplets before duplicate downranking for fusion")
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
    validate_onset(triplets)
    validate_suggestions(triplets)
    result = base.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    if keep_alternatives:
        children = triplets.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
        return _keep_alternatives(result, children, scene_id, base_weight)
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
    if "prior_contact_frame" in children:
        result["prior_contact_frame"] = (
            children.prior_contact_frame.astype("Int64").reindex(indices).reset_index(drop=True)
        )
        for key in ONSET_COLUMNS[1:]:
            result[key] = evidence[key]
    if "suggested_identity_score" in children:
        for key in SUGGESTED:
            result[key] = evidence[key]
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
        score[:old] = _weighted(score[:old], base_weight)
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
