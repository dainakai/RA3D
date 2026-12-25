"""Optional CPU execution of the packed tree walk and frame-local triplet search."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from . import _native

# Older in-place builds understand the original 7-bit feature index only.
MAX_FEATURES = getattr(_native, "MAX_FEATURES", 128)


def _blocks(rows, workers, operation, *, min_rows=8192):
    """Concatenate contiguous row ranges in input order, including partial final blocks."""
    count = max(1, min(32, workers, rows // min_rows))
    if count == 1:
        return operation(0, rows)

    def run(part):
        return operation(rows * part // count, rows * (part + 1) // count)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return b"".join(pool.map(run, range(count)))


def score(packed, matrix, device):
    """Compare in double precision and accumulate in fitted order, like the CUDA path."""
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    words, cuts, leaves, depths, baseline = packed
    data = np.require(matrix.T, requirements=["C", "A"])

    def evaluate(start, stop):
        return _native.score(data, words, cuts, leaves, depths, float(baseline[0, 0]), start, stop)

    # The 277-feature models see only surviving candidates, often a few thousand.
    raw = _blocks(
        len(matrix), _openmp_effective_n_threads(), evaluate, min_rows=1024 if data.shape[0] > 128 else 8192
    )
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def build_grid(points):
    """Use SciPy instead when the frame/depth range is too sparse for a direct index."""
    return _native.build_grid(np.require(points, dtype=np.float64, requirements=["C", "A"]))


def neighbors(grid, queries, bound, workers):
    data = np.require(queries, dtype=np.float64, requirements=["C", "A"])

    def query(start, stop):
        return _native.query_grid(grid, data, bound, start, stop)

    raw = _blocks(len(data), workers, query)
    return np.frombuffer(raw, dtype=np.int32).reshape(-1, 2).T


def motion_fitter(index):
    """Choose the optional line fitter once per recording, before starting threads."""
    if not hasattr(_native, "motion_lines"):
        return None
    frames = np.require(index.frames, dtype="q", requirements=["C", "A"])
    points = np.require(index.points, dtype=np.float64, requirements=["C", "A"])
    diameter = np.require(index.diameter, dtype=np.float64, requirements=["C", "A"])
    return partial(_motion_fit, frames, points, diameter)


def _motion_fit(frames, points, diameter, index, groups, frame, start, stop, scale, prefix, features):
    """Fit all axes with shared observation bounds and report the same per-window statistics."""
    lower = np.require(frame + start, dtype="q", requirements=["C", "A"])
    first = np.require(index.lower_bound(groups, lower), dtype="q", requirements=["C", "A"])
    ends = np.require(index.ends[groups] + 1, dtype="q", requirements=["C", "A"])
    raw = _native.motion_lines(
        frames,
        points,
        diameter,
        first,
        ends,
        lower,
        start,
        stop - start + 1,
        float(scale[0]),
        float(scale[2]),
    )
    values = np.frombuffer(raw, dtype=np.float64).reshape(-1, 13)
    features[prefix + "_count"] = values[:, 11].astype(np.int64)
    features[prefix + "_nearest"] = values[:, 12].astype(np.int64)
    features[prefix + "_diameter"] = values[:, 6]
    features[prefix + "_diameter_mad"] = values[:, 7]
    features[prefix + "_z_mad"] = values[:, 10]
    features[prefix + "_xy_mad"] = np.hypot(values[:, 8], values[:, 9])
    return values[:, :3], values[:, 3:6], values[:, 6]
