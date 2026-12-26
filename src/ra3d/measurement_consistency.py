"""Compare two depth and diameter estimates on identical paths selected using only XY."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .io import require_columns, require_integer, sha256, write_json
from .tracks import optical_number
from .upstream import _check_frames

_COLUMNS = ["x_um", "y_um", "z_um", "rim_z_um", "final_diameter_um", "rim_diameter_um"]


def _paths(rows, max_step, min_second):
    """Find reciprocal, isolated links across consecutive frames. No interpolation across gaps."""
    xy = rows[["x_um", "y_um"]].to_numpy(float)
    frame = rows.frame.to_numpy(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(frame)) + 1, len(rows)]
    following = np.full(len(rows), -1, dtype=np.int64)

    def nearest(tree, query):
        distance, index = tree.query(query, k=2)
        best, other = distance.T
        valid = (best <= max_step) & (other >= min_second) & (other >= 2 * best)
        return index[:, 0], valid

    previous = None
    for i, j in zip(starts[:-1], starts[1:], strict=True):
        current = cKDTree(xy[i:j])
        if previous is not None and frame[i] - frame[i - 1] == 1:
            target, forward = nearest(current, previous.data)
            source, backward = nearest(previous, current.data)
            keep = forward & backward[target] & (source[target] == np.arange(len(target)))
            following[i - len(target) + np.flatnonzero(keep)] = i + target[keep]
        previous = current
    linked = np.flatnonzero(following >= 0)
    has_next_step = following[following[linked]] >= 0
    left = linked[has_next_step]
    middle = following[left]
    right = following[middle]
    # In a run of four or more frames the interior links belong to two triples.
    # Count each adjacent diameter change once.
    first = np.union1d(left, middle)
    return len(linked), (left, middle, right), (first, following[first])


def _paired(original, rim):
    def quantiles(values):
        if not len(values):
            return None
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite measurement differences. Check the coordinate scale.")
        median, p95, p99 = np.quantile(values, [0.5, 0.95, 0.99])
        return dict(median=float(median), p95=float(p95), p99=float(p99))

    return dict(
        count=len(original),
        original=quantiles(original),
        rim=quantiles(rim),
        smaller_with_rim=int((rim < original).sum()),
        unchanged=int((rim == original).sum()),
        larger_with_rim=int((rim > original).sum()),
    )


def compare_measurements(rows, *, max_step_um, min_second_um):
    """Measure temporal consistency, without treating a smoother trajectory as ground truth."""
    max_step = optical_number(max_step_um, "max_step_um", positive=True)
    min_second = optical_number(min_second_um, "min_second_um", positive=True)
    require_integer(rows, ["frame"], name="particles")
    require_columns(rows, _COLUMNS, name="particles", finite=True)
    if rows.empty or any(rows[k].dtype.kind not in "iuf" for k in ["frame", *_COLUMNS]):
        raise ValueError("Expected nonempty numeric particle measurements")
    if (rows.frame < 0).any() or (rows.frame >= 2**63).any():
        raise ValueError("Expected nonnegative frame numbers in the signed 64-bit range")
    if (rows.final_diameter_um <= 0).any() or (rows.rim_diameter_um <= 0).any():
        raise ValueError("Both diameter estimates must be positive")
    if not rows.frame.is_monotonic_increasing:
        rows = rows.sort_values("frame", kind="stable")
    links, (a, b, c), (i, j) = _paths(rows, max_step, min_second)

    def curvature(values):
        z = values.to_numpy(float)
        return np.abs((z[c] - z[b]) - (z[b] - z[a]))

    def step(values):
        diameter = values.to_numpy(float)
        return np.abs(diameter[j] - diameter[i])

    return dict(
        observations=len(rows),
        populated_frames=int(rows.frame.nunique()),
        max_step_um=max_step,
        min_second_um=min_second,
        min_second_to_first_ratio=2,
        isolated_adjacent_pairs=links,
        absolute_depth_second_difference_um=_paired(curvature(rows.z_um), curvature(rows.rim_z_um)),
        absolute_diameter_step_um=_paired(step(rows.final_diameter_um), step(rows.rim_diameter_um)),
    )


def check_measurements(particles, output, *, max_step_um, min_second_um):
    """Check the frame ledger and report both measurements without loading a detector or linker."""
    root, out = Path(particles), Path(output)
    if out.exists():
        raise FileExistsError("Choose a new JSON path for measurement consistency")
    if not root.is_dir():
        raise ValueError("Supply a complete HoloD3 measurement directory")
    table, ledger, manifest = (
        root / k for k in ("particles_3d.csv", "frame_stats.csv", "pipeline_summary.json")
    )
    summary = json.loads(manifest.read_text(encoding="utf-8"))
    selected = summary.get("selected_frames") if isinstance(summary, dict) else None
    if type(selected) is not int or selected < 1:
        raise ValueError("Missing or invalid selected_frames in pipeline_summary.json")
    columns = {"frame", "file", *_COLUMNS}
    rows = pd.read_csv(table, usecols=columns.__contains__, low_memory=False, float_precision="round_trip")
    require_columns(rows, columns, name="HoloD3 measurements")
    if rows.file.isna().any():
        raise ValueError("Missing frame filename in HoloD3 measurements")
    empty = _check_frames(rows, ledger, selected)
    metrics = compare_measurements(rows, max_step_um=max_step_um, min_second_um=min_second_um)
    report = dict(
        schema="ra3d.measurement-consistency.v1",
        scope="Temporal consistency only. No ground truth for accuracy or collision counts.",
        particles_sha256=sha256(table),
        frame_stats_sha256=sha256(ledger),
        pipeline_summary_sha256=sha256(manifest),
        selected_frames=selected,
        empty_frames=empty,
        **metrics,
    )
    write_json(report, out)
    return report
