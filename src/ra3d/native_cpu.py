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


def score_group(forests, matrix):
    """Share one feature matrix and one worker pool across independent outputs."""
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    data = np.require(matrix.T, requirements=["C", "A"])
    rows = len(matrix)
    workers = min(32, _openmp_effective_n_threads())
    blocks = max(1, min(workers, (rows + 1023) // 1024))

    def evaluate(task):
        forest, part = divmod(task, blocks)
        words, cuts, leaves, depths, baseline = forests[forest]
        start, stop = rows * part // blocks, rows * (part + 1) // blocks
        return _native.score(data, words, cuts, leaves, depths, float(baseline[0, 0]), start, stop)

    # The C++ walker releases the GIL. Divide rows, never trees, so each sum
    # uses the original floating-point addition order even on partial blocks.
    tasks = range(len(forests) * blocks)
    if workers == 1 or rows < 128:
        raw = b"".join(map(evaluate, tasks))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            raw = b"".join(pool.map(evaluate, tasks))
    return np.frombuffer(raw, dtype=np.float64).reshape(len(forests), rows)


def triplet_points(relative, groups, diameter, valid, xyz, lags, time_scale, xy, z, jump):
    """Prepare the grid and change flags in one pass, or support a previous extension build."""
    if not hasattr(_native, "triplet_points") or len(lags) != 4:
        return None
    points, changes = _native.triplet_points(
        _long_long(relative),
        _long_long(groups),
        np.require(diameter, dtype=np.float64, requirements=["C", "A"]),
        _long_long(valid),
        *(np.require(axis, dtype=np.float64, requirements=["C", "A"]) for axis in xyz.T),
        lags,
        time_scale,
        xy,
        z,
        jump,
    )
    return np.frombuffer(points, dtype=np.float64).reshape(-1, 4), np.frombuffer(changes, dtype=np.uint8)


def triplet_feature_builder(index, xyz, diameter):
    """Prepare shared observation arrays once for all lags and worker blocks."""
    if not hasattr(_native, "triplet_features"):
        return None
    observations = (
        *(_long_long(v) for v in (index.frames, index.groups, index.starts, index.ends)),
        *(np.require(v, dtype=np.float64, requirements=["C", "A"]) for v in (diameter, *xyz.T)),
    )

    def fill(output, a, b, c, lag, width):
        # Use the same NumPy powers and cube root as candidate search. Small
        # changes here can affect a near-zero volume residual even after casting.
        small = diameter[a] ** 3
        volume = small + diameter[b] ** 3
        raw = _native.triplet_features(
            observations,
            _long_long(a),
            _long_long(b),
            _long_long(c),
            np.cbrt(volume),
            small / volume,
            lag,
            width,
        )
        output[:] = np.frombuffer(raw, dtype=np.float32).reshape(output.shape)

    return fill


def build_grid(points):
    """Use SciPy instead when the frame/depth range is too sparse for a direct index."""
    return _native.build_grid(np.require(points, dtype=np.float64, requirements=["C", "A"]))


def neighbors(grid, queries, bound, workers):
    data = np.require(queries, dtype=np.float64, requirements=["C", "A"])

    def query(start, stop):
        return _native.query_grid(grid, data, bound, start, stop)

    raw = _blocks(len(data), workers, query)
    return np.frombuffer(raw, dtype=np.int32).reshape(-1, 2).T


def parent_pairs(grid, points, flags, bound, workers):
    """Search only marked observations and keep one row per distinct parent pair."""
    if not hasattr(_native, "parent_pairs"):
        return None

    def query(start, stop):
        return _native.parent_pairs(grid, points, bound, start, stop, flags)

    raw = _blocks(len(points), workers, query)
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


def _long_long(values):
    # On LP64 NumPy may keep format 'l' when copying a strided int64 array,
    # even with dtype='q'. Select the buffer format after making it contiguous.
    return np.require(values, dtype=np.int64, requirements=["C", "A"]).view(np.longlong)


def temporal_selection(work, gap, cap, config):
    """Return selected source rows and counts, or defer to the original pandas policy."""
    from .config import GEOMETRY_COLUMNS, KEY_COLUMNS

    if (
        not hasattr(_native, "temporal_selection")
        or work.index.dtype != np.int64
        or not work.index.is_unique
        or work.empty
    ):
        return None
    if any(work[k].dtype != np.int64 for k in KEY_COLUMNS):
        return None
    suppress = bool(config.get("coordinate_suppression", True))
    radius = int(config.get("coordinate_frame_tolerance", 2)) if suppress else -1
    if (suppress and radius < 0) or not all(
        0 <= v <= np.iinfo(np.int32).max for v in (gap, cap, max(0, radius))
    ):
        return None
    packed = _native.temporal_selection(
        _long_long(work[KEY_COLUMNS].to_numpy()),
        np.require(work[GEOMETRY_COLUMNS].to_numpy(), dtype=float, requirements=["C", "A"]),
        np.require(work["_policy_score"].to_numpy(), dtype=float, requirements=["C", "A"]),
        gap,
        cap,
        radius,
        float(config.get("coordinate_xy_tolerance_um", 250.0)) if suppress else 0.0,
        float(config.get("coordinate_z_tolerance_um", 7500.0)) if suppress else 0.0,
    )
    if packed is None:
        return None
    data, modes, capped = packed
    row, first, number, rank = np.frombuffer(data, dtype=np.int32).reshape(-1, 4).T
    selected = work.iloc[row].copy()
    selected["_new_temporal_mode"] = first
    selected["_temporal_mode"] = number
    selected["_lineage_rank"] = rank.astype(np.int64)
    return selected, modes, capped


def continuation_distances(index, units, scale, probes, queries, excluded):
    """Return one distance per parent and probe, or request the usual SciPy search."""
    limit = np.iinfo(np.int32).max
    if not hasattr(_native, "continuation") or max(len(index.frames), len(queries)) > limit:
        return None
    first, last = int(index.frames.min()), int(index.frames.max())
    span = last - first + 1
    if span > min(2_000_000, 4 * len(index.frames)):
        return None
    # Only relative frames and dense group numbers are narrowed to 32 bits.
    # Each probe has two query positions and excludes the same pair of parents.
    keys = np.empty((len(probes), 2, 3), dtype=np.int32)
    keys[:, :, 0] = np.where((probes >= first) & (probes <= last), probes - first, -1)[:, None]
    keys[:, :, 1:] = excluded[:, None, :]
    packed = _native.continuation(
        np.require(index.points, dtype=np.float64, requirements=["C", "A"]),
        np.require(index.diameter, dtype=np.float64, requirements=["C", "A"]),
        (index.frames - first).astype(np.int32),
        index.groups.astype(np.int32),
        np.require(queries, dtype=np.float64, requirements=["C", "A"]),
        keys.reshape(-1, 3),
        scale,
        span,
        units.pixel_pitch_um,
        units.slice_spacing_um,
    )
    return None if packed is None else np.frombuffer(packed, dtype=np.float64)


def motion_fitter(index):
    """Choose the optional line fitter once per recording, before starting threads."""
    if not hasattr(_native, "motion_lines"):
        return None
    frames = _long_long(index.frames)
    points = np.require(index.points, dtype=np.float64, requirements=["C", "A"])
    diameter = np.require(index.diameter, dtype=np.float64, requirements=["C", "A"])
    return partial(_motion_fit, frames, points, diameter)


def _motion_fit(frames, points, diameter, index, groups, frame, start, stop, scale, prefix, features):
    """Fit all axes with shared observation bounds and report the same per-window statistics."""
    lower = _long_long(frame + start)
    first = _long_long(index.lower_bound(groups, lower))
    ends = _long_long(index.ends[groups] + 1)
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
