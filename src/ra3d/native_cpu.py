"""Optional CPU execution of tree walks, frame searches and trajectory fits."""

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


def frame_hits(frames, positions, velocities, ends, offsets, scale, workers):
    """Return indices into ends and observations, or None to use the portable search.

    Scan short frame slices in the order of the original unsorted tree queries.
    Ties can affect both screening and the source row retained by the event model.
    """
    from scipy.spatial import cKDTree

    if not hasattr(_native, "frame_neighbors") or len(frames) > np.iinfo(np.int32).max:
        return None
    first = int(frames.min())
    span = int(frames.max()) - first + 1
    if span > min(2_000_000, 4 * len(frames)) or len(ends) * len(offsets) < 8192:
        return None
    relative = frames - first
    counts = np.bincount(relative)
    largest = int(counts.max())
    if largest > 1024:
        return None
    edges = np.empty(span + 1, dtype=np.int32)
    edges[0] = 0
    np.cumsum(counts, out=edges[1:])
    by_frame = np.argsort(frames, kind="stable")
    points = np.ascontiguousarray(positions[by_frame] / scale, dtype=np.float64)
    if not np.isfinite(points).all():
        return None
    # cKDTree visits each frame in leaf order, preserving input order in a single leaf.
    for f in np.flatnonzero(counts > 16):
        lo, hi = edges[f : f + 2]
        order = cKDTree(points[lo:hi]).indices
        points[lo:hi] = points[lo:hi][order]
        by_frame[lo:hi] = by_frame[lo:hi][order]

    # Bound both query storage and the largest possible set of returned pairs.
    stride = max(1, min(131_072, 8_388_608 // largest) // len(offsets))
    tracks, observations = [], []
    for start in range(0, len(ends), stride):
        end = ends[start : start + stride]
        t = (relative[end, None] + offsets).ravel()
        bounds = np.empty((len(t), 2), dtype=np.int32)
        bounds[:, 0] = edges[t.clip(0, span)]
        bounds[:, 1] = edges[(t + 1).clip(0, span)]
        estimate = (positions[end, None, :] + velocities[end, None, :] * offsets[None, :, None]) / scale
        queries = np.ascontiguousarray(estimate.reshape(-1, 3), dtype=np.float64)
        if not np.isfinite(queries).all():
            return None

        def search(begin, stop):
            return _native.frame_neighbors(points, queries, bounds, begin, stop)

        raw = _blocks(len(queries), workers, search)
        i, j = np.frombuffer(raw, dtype=np.int32).reshape(-1, 2).T
        tracks.append(start + i // len(offsets))
        observations.append(by_frame[j])
    return np.concatenate(tracks), np.concatenate(observations)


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
