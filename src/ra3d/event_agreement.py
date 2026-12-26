"""Measure repeatability of two calibrated lists from the same particle motion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .event_export import read_event_run
from .event_neighbors import event_neighbors
from .io import sha256, write_json, write_table
from .tracks import optical_number

_COLUMNS = ["candidate_id", "review_rank", "score", "candidate_frame", "x_um", "y_um", "z_um"]


def _select(run, origin, budget, threshold):
    events, info = read_event_run(run, event_origin_um=origin)
    scores = events.score.to_numpy(float)
    if (scores[1:] > scores[:-1]).any():
        raise ValueError("Expected a descending score ranking")
    if threshold is not None:
        n = int((scores >= threshold).sum())
    elif budget < len(scores):
        # Exclude the entire group containing the first row outside the budget.
        n = int((scores > scores[budget]).sum())
    else:
        n = len(scores)
    info["selected"] = n
    return events.iloc[:n][_COLUMNS].reset_index(drop=True), info


def _delta(a, b, i, j):
    # Avoid losing low frame bits with large frame offsets.
    dt = np.fromiter(
        (int(y) - int(x) for x, y in zip(a.candidate_frame.iloc[i], b.candidate_frame.iloc[j], strict=True)),
        dtype=np.int64,
        count=len(i),
    )
    dx, dy, dz = (b[key].to_numpy(float)[j] - a[key].to_numpy(float)[i] for key in ("x_um", "y_um", "z_um"))
    return dt, np.hypot(dx, dy), dz


def _match(a, b, frame_tolerance, xy_tolerance_um, z_tolerance_um):
    """Maximize pair count, then minimize the sum of squared relative separations."""
    groups = event_neighbors(
        a,
        b.rename(columns={"candidate_frame": "frame"}),
        frame_tolerance=frame_tolerance,
        xy_tolerance_um=xy_tolerance_um,
        z_tolerance_um=z_tolerance_um,
    )
    ai = np.repeat(list(groups), [len(group) for group in groups.values()]).astype(np.int64)
    bj = np.fromiter((j for group in groups.values() for j in group), dtype=np.int64, count=len(ai))
    a["possible_partners"] = np.bincount(ai, minlength=len(a))
    b["possible_partners"] = np.bincount(bj, minlength=len(b))
    if not len(ai):
        return ai, bj
    dt, xy, dz = _delta(a, b, ai, bj)
    cost = (dt / max(1, frame_tolerance)) ** 2 + (xy / xy_tolerance_um) ** 2 + (dz / z_tolerance_um) ** 2
    # Nonzero weights keep exact coincidences in the sparse graph. Each left
    # vertex has its own dummy column. One dummy costs more than all real edges
    # in any assignment, so a slightly closer pair cannot displace two pairs.
    missing = 4.0 * (min(len(a), len(b)) + 1)
    rows = np.arange(len(a))
    graph = csr_matrix(
        (np.r_[1.0 + cost, np.full(len(a), missing)], (np.r_[ai, rows], np.r_[bj, rows + len(b)])),
        shape=(len(a), len(b) + len(a)),
    )
    i, j = min_weight_full_bipartite_matching(graph)
    real = j < len(b)
    return i[real], j[real]


def _summary(values):
    if not len(values):
        return {"n": 0}
    absolute = np.abs(values)
    return dict(
        n=len(values),
        median=float(np.median(values)),
        median_absolute=float(np.median(absolute)),
        p95_absolute=float(np.quantile(absolute, 0.95)),
        maximum_absolute=float(absolute.max()),
    )


def compare_events(
    reference,
    other,
    output,
    *,
    reference_origin_um,
    other_origin_um,
    review_budget=None,
    threshold=None,
    frame_tolerance=2,
    xy_tolerance_um=100.0,
    z_tolerance_um=500.0,
):
    """Compare complete score prefixes without treating either run as ground truth."""
    out = Path(output)
    if out.exists():
        raise FileExistsError("Choose a new event comparison directory")
    if (review_budget is None) == (threshold is None):
        raise ValueError("Select either a review budget or a threshold")
    if review_budget is not None and (type(review_budget) is not int or review_budget < 1):
        raise ValueError("Supply a positive integer review budget")
    if threshold is not None and not 0 <= optical_number(threshold, "threshold") <= 1:
        raise ValueError("Expected a threshold in [0, 1]")
    if type(frame_tolerance) is not int or not 0 <= frame_tolerance <= np.iinfo(np.int64).max:
        raise ValueError("Supply a nonnegative integer frame tolerance within int64")
    gates = dict(
        frame_tolerance=frame_tolerance,
        xy_tolerance_um=optical_number(xy_tolerance_um, "xy_tolerance_um", positive=True),
        z_tolerance_um=optical_number(z_tolerance_um, "z_tolerance_um", positive=True),
    )
    a, left = _select(reference, reference_origin_um, review_budget, threshold)
    b, right = _select(other, other_origin_um, review_budget, threshold)
    if left["scene_id"] != right["scene_id"] or left["fps"] != right["fps"]:
        raise ValueError("Expected two runs of the same scene at the same frame rate")
    i, j = _match(a, b, **gates)
    dt, xy, dz = _delta(a, b, i, j)
    pairs = a.iloc[i].reset_index(drop=True).add_prefix("reference_")
    pairs = pairs.join(b.iloc[j].reset_index(drop=True).add_prefix("other_"))
    pairs = pairs.assign(delta_frames=dt, xy_distance_um=xy, delta_z_um=dz)
    out.mkdir(parents=True, exist_ok=False)
    files = {"pairs.csv": sha256(write_table(pairs, out / "pairs.csv"))}
    for side, table, matched, meta in [("reference", a, i, left), ("other", b, j, right)]:
        meta["without_partner"] = int(table.possible_partners.eq(0).sum())
        meta["multiple_partners"] = int(table.possible_partners.gt(1).sum())
        meta["unpaired"] = len(table) - len(matched)
        filename = f"{side}_only.csv"
        files[filename] = sha256(write_table(table.drop(index=matched), out / filename))
    union = len(a) + len(b) - len(pairs)
    report = dict(
        schema="ra3d.event-agreement.v1",
        reference=left,
        other=right,
        review_budget=review_budget,
        threshold=threshold,
        gates=gates,
        paired=len(pairs),
        jaccard=len(pairs) / union if union else None,
        delta_frames=_summary(dt),
        xy_distance_um=_summary(xy),
        delta_z_um=_summary(dz),
        files_sha256=files,
    )
    write_json(report, out / "agreement.json")
    return report
