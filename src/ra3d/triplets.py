"""Find two parent observations followed by a potential child, even across broken links."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ._core.windows import TrackIndex
from .config import Units
from .event_projection import DepthCalibration

LAGS = (1, 3, 7, 11)
SUPPRESSION_FRAMES = 5
PARENT_IDS = ["small_parent_track_id", "large_parent_track_id"]
TRIPLET_IDS = [*PARENT_IDS, "child_track_id"]
_TIME_SCALE = 2.0
_DIAMETER_JUMP_UM = 5.0
_EPS = 1e-10
_FEATURE_BLOCK = 30_000
_FEATURE_COUNT = 115
_SEARCH_BLOCK = 30_000


def _neighbors(tree, queries, radius, workers):
    """Return every neighbor. A fixed-width first pass avoids most variable-length lists."""
    bound = radius + _EPS
    if not isinstance(tree, cKDTree):
        from .native_cpu import neighbors

        return neighbors(tree, queries, bound, workers)
    # Per-query results are independent. Avoid starting a thread pool for short clips.
    count = workers if len(queries) >= 8192 else 1
    distances, rows = tree.query(queries, distance_upper_bound=bound, k=8, workers=count)
    full = distances[:, -1] <= bound
    left, column = np.nonzero((~full[:, None]) & (distances <= bound))
    right = rows[left, column]
    if full.any():
        # Eight is a buffer size, never a density cap. Repeat only saturated queries.
        dense = np.flatnonzero(full)
        groups = tree.query_ball_point(
            queries[dense],
            bound,
            return_sorted=False,
            workers=count if len(dense) >= 8192 else 1,
        )
        counts = np.fromiter(map(len, groups), dtype=np.int64)
        left = np.r_[left, np.repeat(dense, counts)]
        right = np.r_[right, np.concatenate(groups).astype(np.int64)]
    return left, right


def _limits(lag):
    return min(1800.0, 750.0 + 140.0 * (lag - 1)), 1800.0 + 120.0 * (lag - 1)


def _changes(index, diameter):
    """Flag gaps, endings and size changes over each lookahead in a single byte per row."""
    frame, group = index.frames, index.groups
    changes = np.zeros(len(frame), dtype=np.uint8)
    for bit, lag in enumerate(LAGS):
        changes[-lag:] |= 1 << bit
        discontinuity = (
            (group[lag:] != group[:-lag])
            | (frame[lag:] - frame[:-lag] != lag)
            | (abs(diameter[lag:] - diameter[:-lag]) > _DIAMETER_JUMP_UM)
        )
        changes[:-lag] |= discontinuity.astype(np.uint8) << bit
    return changes


def _children(tree, valid, relative, xyz, diameter, lag, a, b, workers):
    """Return compatible child observations for one block of eligible parent pairs."""
    xy, z = _limits(lag)
    max_xy, max_z = _limits(max(LAGS))
    da, db = diameter[a], diameter[b]
    small_volume = da**3
    volume = small_volume + db**3
    weight = small_volume / volume
    x, y, depth = xyz.T
    # Gather one coordinate at a time. Avoid building three temporary N-by-3 arrays.
    cx, cy, cz = (q[b] + weight * (q[a] - q[b]) for q in (x, y, depth))
    query = np.column_stack([(relative[a] + lag) * _TIME_SCALE, cx / max_xy, cy / max_xy, cz / max_z])
    pair, child = _neighbors(tree, query, 0.85 * max(xy / max_xy, z / max_z), workers)
    c = valid[child]
    dc = diameter[c]
    # Small partners can give an unresolvable increase of the larger diameter.
    size_ok = (abs(dc / np.cbrt(volume)[pair] - 1) < 0.15) & (
        (dc - db[pair] >= 1) | (da[pair] < 0.5 * db[pair])
    )
    pair, c = pair[size_ok], c[size_ok]
    dx = (x[c] - cx[pair]) / xy
    dy = (y[c] - cy[pair]) / xy
    dz = (depth[c] - cz[pair]) / z
    keep = np.sqrt(dx * dx + dy * dy + dz * dz) <= 0.85
    pair = pair[keep]
    return a[pair], b[pair], c[keep]


def _ordered_rows(a, b, c, observations):
    """Sort the three observation row numbers together within one lag."""
    # All three arrays index the same table and come from np.flatnonzero.
    # With at most 2**21 rows, the key fits in a nonnegative signed int64.
    # Equal keys represent the same triple, so no tie permutation is needed.
    if observations <= 1 << 21 and a.dtype == b.dtype == c.dtype == np.int64:
        keys = (a << 42) | (b << 21) | c
        keys.sort()
        mask = (1 << 21) - 1
        return keys >> 42, (keys >> 21) & mask, keys & mask
    order = np.lexsort((c, b, a))
    return a[order], b[order], c[order]


def _triplet_rows(index, xyz, diameter, workers=1, *, native_search=None):
    """Search normalized space and time, then check each physical gate in micrometres."""
    frame = index.frames
    if int(frame.max()) - int(frame.min()) > 2**50:
        raise ValueError("Frame range too large for exact frame separation")
    relative = frame - frame.min()
    valid = np.flatnonzero(diameter >= 20.0)
    max_xy, max_z = _limits(max(LAGS))
    prepared = None
    if native_search is not None:
        from .native_cpu import triplet_points

        prepared = triplet_points(
            relative, index.groups, diameter, valid, xyz, LAGS, _TIME_SCALE, max_xy, max_z, _DIAMETER_JUMP_UM
        )
    if prepared is None:
        changed = _changes(index, diameter)
        # A time separation of one frame alone exceeds the largest search radius.
        points = np.empty((len(valid), 4), dtype=np.float64)
        points[:, 0] = relative[valid] * _TIME_SCALE
        for axis, scale in enumerate((max_xy, max_xy, max_z)):
            points[:, axis + 1] = xyz[:, axis][valid] / scale
    else:
        points, changed = prepared
    flags = changed[valid]
    tree = None
    pairs = None
    if native_search is not None:
        from .native_cpu import build_grid, parent_pairs

        tree = build_grid(points)
        native_search["neighbor_search"] = "scipy" if tree is None else "native"
        if tree is not None:
            pairs = parent_pairs(tree, points, flags, 1.0 + _EPS, workers)
    parallel = tree is not None and workers > 1 and np.count_nonzero(flags) >= 8192
    if pairs is None:
        if tree is None:
            tree = cKDTree(points, leafsize=24, balanced_tree=False, compact_nodes=False)
        anchor = np.flatnonzero(flags)
        left, right = _neighbors(tree, points[anchor], 1.0, workers)
        i, j = valid[anchor[left]], valid[right]
        # The same pair is generated twice only if both rows are anchors.
        once = (i < j) | (changed[j] == 0)
        i, j = i[once], j[once]
        i, j = np.minimum(i, j), np.maximum(i, j)
    else:
        i, j = valid[pairs[0]], valid[pairs[1]]
    first = diameter[i] <= diameter[j]
    small, large = np.where(first, i, j), np.where(first, j, i)
    dx, dy, dz = (q[small] - q[large] for q in xyz.T)
    separation = np.sqrt(dx * dx + dy * dy)
    gap = separation - (diameter[small] + diameter[large]) * 0.5
    active = changed[small] | changed[large]

    def parents():
        for bit, lag in enumerate(LAGS):
            xy, z = _limits(lag)
            near = (
                ((active & (1 << bit)) != 0)
                & ((separation / xy) ** 2 + (dz / z) ** 2 <= 1)
                & (gap <= 350.0 + 120.0 * (lag - 1))
                & (separation >= 5.0)
            )
            yield lag, small[near], large[near]

    def sorted_rows(lag, a, b, c):
        # Resolve ties across every block, independent of the traversal or completion order.
        return lag, *_ordered_rows(a, b, c, len(frame))

    args = tree, valid, relative, xyz, diameter
    if not parallel:
        for lag, a, b in parents():
            yield sorted_rows(lag, *_children(*args, lag, a, b, workers))
        return

    # The frame/depth grid is immutable. Each block has one thread, including
    # its grid queries. Do not start a second thread pool inside each lookup.
    with ThreadPoolExecutor(max_workers=min(4, workers)) as pool:
        pending = {}
        for lag, a, b in parents():
            pending[lag] = [
                pool.submit(_children, *args, lag, a[k : k + _SEARCH_BLOCK], b[k : k + _SEARCH_BLOCK], 1)
                for k in range(0, max(1, len(a)), _SEARCH_BLOCK)
            ]
        for lag, tasks in pending.items():
            parts = zip(*(job.result() for job in tasks), strict=True)
            yield sorted_rows(lag, *(np.concatenate(p) for p in parts))


def _vector(features, name, values):
    for axis, column in zip("xyz", values.T, strict=True):
        features[f"{name}_{axis}"] = column
    features[f"{name}_xy"] = np.hypot(values[:, 0], values[:, 1])
    features[f"{name}_az"] = abs(values[:, 2])


def _velocity(features, name, index, xyz, diameter, rows, direction, positions):
    """Use only consecutive observations on this ID. Missing support remains NaN."""
    frame, group = index.frames, index.groups
    features[name + "_since_start"] = np.minimum(frame[rows] - frame[index.starts[group[rows]]], 25)
    features[name + "_remaining"] = np.minimum(frame[index.ends[group[rows]]] - frame[rows], 25)
    neighbor = np.clip(rows + direction, 0, len(frame) - 1)
    same = (group[neighbor] == group[rows]) & (frame[neighbor] - frame[rows] == direction)
    velocity = np.where(same[:, None], (xyz[neighbor] - positions) * direction, np.nan)
    _vector(features, name + "_velocity", velocity)
    features[name + "_diameter_change"] = np.where(same, abs(diameter[neighbor] - diameter[rows]), np.nan)
    other = np.clip(rows - direction, 0, len(frame) - 1)
    same = (group[other] == group[rows]) & (frame[other] - frame[rows] == -direction)
    features[name + "_other_same"] = same
    features[name + "_other_diameter_change"] = np.where(same, abs(diameter[other] - diameter[rows]), np.nan)
    return velocity


def _transition(features, index, xyz, diameter, a, b, c, lag, xc):
    """Measure changes immediately before the child, distinct from those at the parent lag."""
    f, group = index.frames, index.groups
    for key, rows in (("a", a), ("b", b)):
        end = index.ends[group[rows]]
        features[key + "_to_end"] = np.clip(f[end] - f[c], -20, 20)
        previous = np.minimum(rows + lag - 1, len(f) - 1)
        prior = (group[previous] == group[rows]) & (f[previous] == f[c] - 1)
        features[key + "_prior"] = prior
        features[key + "_prior_diameter"] = np.where(prior, diameter[previous] - diameter[rows], np.nan)
        current = np.minimum(previous + 1, len(f) - 1)
        present = (group[current] == group[rows]) & (f[current] == f[c]) & prior
        features[key + "_at_child"] = present
        features[key + "_change_now"] = np.where(present, diameter[current] - diameter[previous], np.nan)
        features[key + "_would_gain"] = np.where(prior, diameter[c] - diameter[previous], np.nan)
        features[key + "_prior_xy"] = np.where(
            prior, np.linalg.norm(xyz[previous, :2] - xc[:, :2], axis=1), np.nan
        )
        features[key + "_prior_z"] = np.where(prior, xyz[previous, 2] - xc[:, 2], np.nan)
    previous = np.maximum(c - 1, 0)
    prior = (group[previous] == group[c]) & (f[previous] == f[c] - 1)
    features["c_change_now"] = np.where(prior, diameter[c] - diameter[previous], np.nan)
    features["c_change_xy"] = np.where(prior, np.linalg.norm(xyz[previous, :2] - xc[:, :2], axis=1), np.nan)
    features["c_previous_parent"] = np.where(
        prior,
        np.minimum(abs(diameter[a] - diameter[previous]), abs(diameter[b] - diameter[previous])),
        np.nan,
    )
    features["c_change_ratio"] = features["c_change_now"] / diameter[c]
    features["from_other"] = features["new_child"] & prior
    features["rate"] = features["step_xy"] / lag
    features["rate_z"] = features["step_az"] / lag
    features["gap_rate"] = features["xy_gap"] / lag


def _features(index, xyz, diameter, a, b, c, lag, width):
    da, db, dc = diameter[a], diameter[b], diameter[c]
    radius_sum = (da + db) * 0.5
    small_volume = da**3
    volume = small_volume + db**3
    expected = np.cbrt(volume)
    weight = (small_volume / volume)[:, None]
    xa, xb, xc = xyz[a], xyz[b], xyz[c]
    delta = xa - xb
    center = xb + weight * delta
    same_small = index.groups[a] == index.groups[c]
    same_large = index.groups[b] == index.groups[c]
    features = {
        "lag": np.full(len(c), lag),
        "small": da,
        "large": db,
        "child": dc,
        "ratio": da / db,
        "gain": dc - db,
        "relative_gain": dc / db - 1,
        "volume_error": dc - expected,
        "volume_relative": dc / expected - 1,
        "volume_abs": abs(dc - expected),
        "relative_abs": abs(dc / expected - 1),
        "same_small": same_small,
        "same_large": same_large,
        "new_child": ~same_small & ~same_large,
    }
    _vector(features, "sep", delta)
    _vector(features, "small_step", xc - xa)
    _vector(features, "large_step", xc - xb)
    step = xc - center
    _vector(features, "step", step)
    features["xy_gap"] = features["sep_xy"] - radius_sum
    features["xy_ratio"] = features["sep_xy"] / radius_sum
    features["z_gap"] = features["sep_az"] - radius_sum
    features["xyz_gap"] = np.linalg.norm(delta, axis=1) - radius_sum
    va = _velocity(features, "a", index, xyz, diameter, a, -1, xa)
    vb = _velocity(features, "b", index, xyz, diameter, b, -1, xb)
    vc = _velocity(features, "c", index, xyz, diameter, c, 1, xc)
    parent_velocity = weight * va + (1 - weight) * vb
    _vector(features, "residual", step - parent_velocity * lag)
    _vector(features, "child_residual", step - vc * lag)
    _vector(features, "velocity_gap", vc - parent_velocity)
    _vector(features, "in_relative", va - vb)
    expected_difference = (xa + va * lag) - (xb + vb * lag)
    features["expected_xy_gap"] = np.linalg.norm(expected_difference[:, :2], axis=1) - radius_sum
    features["expected_xyz_gap"] = np.linalg.norm(expected_difference, axis=1) - radius_sum
    features["edge"] = np.minimum(xc[:, :2], width - xc[:, :2]).min(axis=1)
    _transition(features, index, xyz, diameter, a, b, c, lag, xc)
    return features


def triplet_features(tracks, calibration: DepthCalibration, units=Units()):
    """Return aligned event geometry and classifier inputs for one raw linked recording."""
    for key in ("scene_id", "synth_seed"):
        if key in tracks and (tracks[key].isna().any() or tracks[key].nunique() > 1):
            raise ValueError("Supply observations from one recording at a time")
    return _indexed_features(TrackIndex(tracks), calibration, units)


def _indexed_features(index, calibration, units, *, workers=1, native_search=None):
    """Share the ordered observations with the optional motion verifier."""
    shift = calibration.offset_um(units)
    if index.ids.min() < 0:
        raise ValueError("Expected nonnegative track IDs")
    pitch = units.pixel_pitch_um
    xyz = index.points * [pitch, pitch, units.slice_spacing_um]
    diameter = index.diameter * pitch
    if not np.isfinite(xyz).all() or not np.isfinite(diameter).all():
        raise ValueError("Nonfinite coordinates or diameters in physical units")
    ids, frames = index.ids[index.groups], index.frames

    # Keep the order chosen by the search even when workers finish out of order.
    # A child's competitors can occur in different blocks or at different lags.
    rows = list(_triplet_rows(index, xyz, diameter, workers, native_search=native_search))
    a, b, c = (np.concatenate([part[k] for part in rows]) for k in (1, 2, 3))
    events = pd.DataFrame(
        {
            PARENT_IDS[0]: ids[a],
            PARENT_IDS[1]: ids[b],
            "child_track_id": ids[c],
            "parent_frame": frames[a],
            "candidate_frame": frames[c],
            "x_um": xyz[c, 0],
            "y_um": xyz[c, 1],
            "z_um": xyz[c, 2] + shift,
        },
        copy=False,
    )
    tasks = []
    start = 0
    for lag, parents, _, _ in rows:
        stop = start + len(parents)
        for i in range(start, stop, _FEATURE_BLOCK):
            tasks.append((lag, slice(i, min(i + _FEATURE_BLOCK, stop))))
        start = stop
    if not tasks:
        # Generate the usual column names even if there are no candidates.
        tasks.append((LAGS[0], slice(0, 0)))

    # All geometry stays in float64 until the final cast. Each worker owns
    # disjoint columns of the feature-major array consumed by the native trees.
    data = np.empty((_FEATURE_COUNT, len(a)), dtype=np.float32)
    width = units.image_size_px * pitch
    native_fill = None
    if native_search is not None and len(a):
        from .native_cpu import triplet_feature_builder

        native_fill = triplet_feature_builder(index, xyz, diameter)
        if native_fill is not None:
            # The Python definition is the single source for feature names.
            names = tuple(_features(index, xyz, diameter, a[:0], b[:0], c[:0], LAGS[0], width))

    def fill(task):
        lag, sl = task
        if native_fill is not None:
            native_fill(data[:, sl], a[sl], b[sl], c[sl], lag, width)
            return names
        features = _features(index, xyz, diameter, a[sl], b[sl], c[sl], lag, width)
        np.stack(tuple(features.values()), out=data[:, sl], casting="unsafe")
        return tuple(features)

    if native_search is not None and workers > 1 and len(frames) >= 8192 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
            columns = list(pool.map(fill, tasks))
    else:
        columns = list(map(fill, tasks))
    if any(names != columns[0] for names in columns[1:]):
        raise ValueError("Inconsistent feature order across triplet blocks")
    if units.height_um != width:
        # Both the native and NumPy kernels use a square field. Replace their
        # one field-dependent feature before either classifier reads it.
        x, y = xyz[c, :2].T
        data[columns[0].index("edge")] = np.minimum.reduce([x, y, width - x, units.height_um - y])
    return events, pd.DataFrame(data.T, columns=columns[0], copy=False)
