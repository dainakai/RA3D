"""Raw-trajectory evidence for coalescence and for parents that may still be visible."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ._core.windows import TrackIndex, median, ordered_blocks
from .config import Units
from .contact_timing import timing_features
from .io import require_columns, require_integer
from .rerank import event_features


def stabilize_depth_features(features):
    """Remove round-off from axial fit errors in a newly computed v6 feature matrix.

    On a linear fit, the same particle's extrapolated depths and velocities can
    agree to machine precision. Some learned tree thresholds separate differences
    of order 1e-12 µm. Treat negligible residuals as exact agreement, preserving
    missing fits, positions, signed velocities and actual motion between tracks.
    """
    tolerance = 1e-8  # µm for distances and µm/frame for the velocity difference
    changed = {}
    for key in features:
        if key in ("base_survivor_post_z", "base_survivor_delta_v_z") or key.endswith(("_z_rms", "_z_mad")):
            values = features[key]
            tiny = values.abs().lt(tolerance) & values.ne(0)
            changed[key] = int(tiny.sum())
            if changed[key]:
                features[key] = values.mask(tiny, 0.0)
    return dict(tolerance_um=tolerance, tolerance_um_per_frame=tolerance, zeroed=changed)


def _line_fit(index, groups, frame, start, stop, scale, prefix, features):
    """Extrapolate to frame zero relative to each proposal, using true time gaps."""
    if (
        index.motion_fit is not None
        and -32 <= start <= stop <= 32
        and stop - start < 32
        and scale[0] == scale[1]
    ):
        return index.motion_fit(index, groups, frame, start, stop, scale, prefix, features)
    rows, valid = index.window(groups, frame, start, stop)
    time = index.frames[rows] - frame[:, None]
    count = valid.sum(axis=1)
    sizes = index.diameter[rows] * scale[0]
    xyz = index.points[rows] * scale
    diameter = median(sizes, valid)
    # A robust initial slope joins medians of equally sized early and late halves.
    # window() packs valid observations first, even across missing frames.
    offsets = np.arange(valid.shape[1])
    half = count[:, None] // 2
    left = valid & (offsets < half)
    right = valid & (offsets >= count[:, None] - half)
    duration = median(time, right) - median(time, left)
    velocity = np.column_stack(
        [(median(axis, right) - median(axis, left)) / duration for axis in np.moveaxis(xyz, 2, 0)]
    )
    origin = np.column_stack([median(xyz[:, :, k] - velocity[:, k, None] * time, valid) for k in range(3)])
    residual = abs(xyz - origin[:, None, :] - time[:, :, None] * velocity[:, None, :])
    mad = np.column_stack([median(residual[:, :, k], valid) for k in range(3)])
    # Downweight residuals separately by axis. An axial outlier can still be
    # informative for the projected trajectory. Floors are in micrometres.
    tolerance = 3 * mad + np.array([4.0, 4.0, 15.0])
    weights = np.nan_to_num(valid[:, :, None] / (1 + (residual / tolerance[:, None, :]) ** 2), nan=0.0)
    total = np.maximum(weights.sum(axis=1), 1e-5)
    t_mean = np.einsum("nt,ntc->nc", time, weights) / total
    mean = (xyz * weights).sum(axis=1) / total
    centered = time[:, :, None] - t_mean[:, None, :]
    slope = (weights * centered * (xyz - mean[:, None, :])).sum(axis=1) / np.maximum(
        1e-5, (weights * centered**2).sum(axis=1)
    )
    position = mean - t_mean * slope
    position[count < 2] = np.nan
    slope[count < 2] = np.nan
    features[prefix + "_count"] = count
    features[prefix + "_nearest"] = np.where(valid, abs(time), 100).min(axis=1)
    features[prefix + "_diameter"] = diameter
    features[prefix + "_diameter_mad"] = median(abs(sizes - diameter[:, None]), valid)
    features[prefix + "_z_mad"] = mad[:, 2]
    features[prefix + "_xy_mad"] = np.hypot(mad[:, 0], mad[:, 1])
    return position, slope, diameter


def _reference_offsets(index, events, units):
    """Offsets relative to the previous estimate, in frames and micrometres."""
    frame = events.candidate_frame.to_numpy(np.int64)
    vanished = index.find(events.vanished_track_id.to_numpy(np.int64))
    survivor = index.find(events.survivor_track_id.to_numpy(np.int64))
    width = units.image_size_px * units.pixel_pitch_um
    result = {
        "survivor_history": np.minimum(frame - index.frames[index.starts[survivor]], 50),
        "survivor_future": np.minimum(index.frames[index.ends[survivor]] - frame, 50),
        "vanished_history": np.minimum(frame - index.frames[index.starts[vanished]], 50),
        "side_distance": np.minimum(events.x_um, width - events.x_um),
        "top_distance": np.minimum(events.y_um, 2500.0),
        "bottom_distance": np.minimum(units.height_um - events.y_um, 2500.0),
    }
    for axis in "xyz":
        result["prior_delta_" + axis] = events[f"{axis}_um_raw"] - events[f"{axis}_um"]
    return pd.DataFrame(result)


def _closest_time(displacement, velocity, axes):
    """Signed time of closest approach under uniform motion, regularized at zero speed."""
    delta, speed = displacement[:, :axes], velocity[:, :axes]
    return -np.sum(delta * speed, axis=1) / (np.sum(speed**2, axis=1) + 0.01)


def _directions(events, a, va, b, vb, c, vc, fraction, radius_sum):
    """Keep signed motion for center correction, reusing the robust parent and child fits."""
    position = events[["x_um", "y_um", "z_um"]].to_numpy(float)
    center = fraction * a + (1 - fraction) * b
    velocity = fraction * va + (1 - fraction) * vb
    out = {}

    def vector(name, values):
        for axis, column in zip("xyz", values.T, strict=True):
            out[f"{name}_{axis}"] = column

    vector("center_offset", center - position)
    vector("child_offset", c - position)
    vector("vanished_velocity", va)
    vector("survivor_velocity", vb)
    vector("child_velocity", vc)
    vector("separation", a - b)
    vector("approach", va - vb)
    vector("velocity_change", velocity - vc)
    vector("child_displacement", c - center)
    for axes, prefix in [(2, "xy_"), (3, "xyz_")]:
        closest = _closest_time(a - b, va - vb, axes)
        distance = np.linalg.norm(((a - b) + closest[:, None] * (va - vb))[:, :axes], axis=1)
        speed = np.linalg.norm((va - vb)[:, :axes], axis=1)
        contact = closest - np.sqrt(np.maximum(0, radius_sum**2 - distance**2)) / (speed + 1e-3)
        out[prefix + "minimum"] = distance
        out[prefix + "gap"] = distance - radius_sum
        out[prefix + "closest_time"] = closest
        out[prefix + "contact_time"] = contact
        out[prefix + "vanished_child_time"] = _closest_time(a - c, va - vc, axes)
        out[prefix + "survivor_child_time"] = _closest_time(b - c, vb - vc, axes)
        out[prefix + "center_child_time"] = _closest_time(center - c, velocity - vc, axes)
        out[prefix + "vanished_arrival"] = _closest_time(a - position, va, axes)
        out[prefix + "survivor_arrival"] = _closest_time(b - position, vb, axes)
        out[prefix + "child_arrival"] = _closest_time(c - position, vc, axes)
        out[prefix + "center_arrival"] = _closest_time(center - position, velocity, axes)
        vector(prefix + "contact_offset", center + np.clip(contact, -15, 15)[:, None] * velocity - position)
    return pd.DataFrame(out)


def _transfer(index, events, units, inner, outer, directional):
    """Compare parent motion with the observed post-event position, speed and volume."""
    frame = events.candidate_frame.to_numpy(np.int64)
    vanished = index.find(events.vanished_track_id.to_numpy(np.int64))
    survivor = index.find(events.survivor_track_id.to_numpy(np.int64))
    scale = np.array([units.pixel_pitch_um, units.pixel_pitch_um, units.slice_spacing_um])
    out = {}
    a, va, da = _line_fit(index, vanished, frame, -outer, -inner, scale, "vanished", out)
    b, vb, db = _line_fit(index, survivor, frame, -outer, -inner, scale, "survivor", out)
    c, vc, dc = _line_fit(index, survivor, frame, inner, outer, scale, "after", out)

    def distance(name, delta):
        out[name + "_xy"] = np.linalg.norm(delta[:, :2], axis=1)
        out[name + "_z"] = abs(delta[:, 2])

    fraction = (da**3 / (da**3 + db**3))[:, None]
    distance("parents", a - b)
    distance("vanished_after", a - c)
    distance("survivor_after", b - c)
    distance("velocity_vanished", va - vc)
    distance("velocity_survivor", vb - vc)
    distance("center", fraction * a + (1 - fraction) * b - c)
    distance("momentum", fraction * va + (1 - fraction) * vb - vc)
    out["gain"] = dc - np.fmax(da, db)
    out["diameter_error"] = dc - np.cbrt(da**3 + db**3)
    out["absolute_error"] = abs(out["diameter_error"])
    out["relative_speed"] = np.linalg.norm(va - vb, axis=1)
    out["smaller_diameter"] = np.fmin(da, db)
    out["volume_share"] = fraction[:, 0]
    out["center_ratio"] = out["center_xy"] / (np.fmin(out["vanished_after_xy"], out["survivor_after_xy"]) + 1)
    out["momentum_ratio"] = out["momentum_xy"] / (
        np.fmin(out["velocity_vanished_xy"], out["velocity_survivor_xy"]) + 0.1
    )
    separation, velocity = a - b, va - vb
    offset = -(separation * velocity).sum(axis=1) / (np.sum(velocity**2, axis=1) + 1e-5)
    radius_sum = 0.5 * (da + db)
    out["closest_time"] = offset
    out["minimum_distance"] = np.linalg.norm(separation + offset[:, None] * velocity, axis=1)
    out["minimum_gap"] = out["minimum_distance"] - radius_sum
    # For a near miss this equals closest_time. minimum_gap retains its sign.
    out["contact_time"] = offset - np.sqrt(np.maximum(radius_sum**2 - out["minimum_distance"] ** 2, 0)) / (
        out["relative_speed"] + 1e-6
    )
    out["current_gap"] = np.linalg.norm(separation, axis=1) - radius_sum
    out["gap_within_five"] = (
        np.linalg.norm(separation + np.clip(offset, -5, 5)[:, None] * velocity, axis=1) - radius_sum
    )
    out["diameter_change_survivor"] = dc - db
    out["diameter_change_vanished"] = dc - da
    out["single_parent_error"] = np.fmin(abs(dc - db), abs(dc - da))
    out["volume_advantage"] = out["single_parent_error"] - out["absolute_error"]
    directions = _directions(events, a, va, b, vb, c, vc, fraction, radius_sum) if directional else None
    return pd.DataFrame(out), np.column_stack([a, va, da, b, vb, db]), directions


def _continuation_distances(sample, groups, queries, vanished, survivor):
    """Nearest observation on a different track, capped at 100 normalized units."""
    # Direct distances avoid constructing a tree for small frame batches.
    # Bound the temporary float64 distance matrix to 512 KiB.
    if len(sample) * len(queries) <= 65536:
        distances = cdist(queries, sample)
    else:
        # There is only one row per track per frame. At most two of the
        # three nearest observations can belong to the two excluded tracks.
        k = list(range(1, min(3, len(sample)) + 1))
        distances, nearby = cKDTree(sample).query(queries, k=k)
        groups = groups[nearby]
    distances[(groups == vanished[:, None]) | (groups == survivor[:, None])] = 100.0
    return np.minimum(100.0, distances.min(axis=1))


def _search_frames(index, units, scale, probes, queries, excluded):
    """Use the same normalized coordinates and exclusions in both search implementations."""
    if index.motion_fit is not None:
        from .native_cpu import continuation_distances

        result = continuation_distances(index, units, scale, probes, queries, excluded)
        if result is not None:
            return result

    pitch = units.pixel_pitch_um
    samples = np.column_stack(
        [index.points * np.array([pitch, pitch, units.slice_spacing_um]), index.diameter * pitch]
    )
    order = np.argsort(index.frames, kind="stable")
    times = index.frames[order]
    valid = np.flatnonzero(np.isfinite(queries).all(axis=1))
    permutation = valid[np.argsort(probes[valid // 2])]
    unique, starts, counts = np.unique(probes[permutation // 2], return_index=True, return_counts=True)
    values = np.full(len(queries), np.nan)
    first = np.searchsorted(times, unique)
    last = np.searchsorted(times, unique, side="right")
    for lo, hi, start, count in zip(first, last, starts, counts, strict=True):
        if lo == hi:
            continue
        rows = order[lo:hi]
        positions = permutation[start : start + count]
        vanished, survivor = excluded[positions // 2].T
        values[positions] = _continuation_distances(
            samples[rows] / scale, index.groups[rows], queries[positions], vanished, survivor
        )
    return values


def _continuation(index, events, state, units):
    """Look for a different track near either parent's extrapolated path after the encounter."""
    frame = events.candidate_frame.to_numpy(np.int64)
    end = events.vanished_end_frame.to_numpy(np.int64)
    vanished = index.find(events.vanished_track_id.to_numpy(np.int64))
    survivor = index.find(events.survivor_track_id.to_numpy(np.int64))
    offsets = np.array([5, 9, 14, 21])
    scale = np.array([45.0, 45.0, 230.0, 9.0])
    probes = (np.maximum(frame, end)[:, None] + offsets).ravel()
    # Construct both parents' extrapolations together and query each
    # observed frame once. Missing fits or frames retain NaN.
    target = np.repeat(np.arange(len(frame)), len(offsets))
    elapsed = probes - frame[target]
    queries = np.empty((len(probes), 2, 4))
    for parent, start in enumerate((0, 7)):
        p = state[target, start : start + 7]
        queries[:, parent, :3] = p[:, :3] + p[:, 3:6] * elapsed[:, None]
        queries[:, parent, 3] = p[:, 6]
    queries = queries.reshape(-1, 4) / scale
    excluded = np.column_stack((vanished, survivor))[target]
    values = _search_frames(index, units, scale, probes, queries, excluded)
    a, b = values.reshape((len(frame), len(offsets), 2)).transpose(2, 0, 1)
    out = {}
    for name, distances in [("vanished", a), ("survivor", b), ("either", np.fmin(a, b))]:
        for i, offset in enumerate(offsets):
            out[f"{name}_at_{offset}"] = distances[:, i]
        out[name + "_best"] = np.fmin.reduce(distances, axis=1)
        out[name + "_possible"] = (distances < 3.0).sum(axis=1)
    return pd.DataFrame(out)


def extended_event_features(
    events,
    tracks,
    raw_tracks,
    units=Units(),
    *,
    directional=False,
    contact_timing=False,
    workers=1,
    native_motion=False,
):
    """Combine smoothed motion with two robust fits and four searches on raw observations."""
    if contact_timing and not directional:
        raise ValueError("Contact timing requires signed motion")
    require_columns(events, ["base_score"], name="events", finite=True)
    require_integer(events, ["candidate_frame_raw", "vanished_end_frame"], name="events")
    events = events.reset_index(drop=True)
    pieces = [event_features(events, tracks, units).add_prefix("base_")]
    index = TrackIndex(raw_tracks, native_motion=native_motion)
    directions = []
    if directional:
        require_columns(events, ["x_um_raw", "y_um_raw", "z_um_raw", "z_um"], name="events", finite=True)
        directions.append(_reference_offsets(index, events, units))
    for inner, outer in [(3, 16), (6, 30)]:

        def fit(start, lo=inner, hi=outer):
            return _transfer(index, events.iloc[start : start + 4096], units, lo, hi, directional)

        blocks = list(ordered_blocks(fit, range(0, len(events), 4096), workers))
        pieces.append(pd.concat([x for x, _, _ in blocks], ignore_index=True).add_prefix(f"fit{outer}_"))
        if directional:
            directions.append(
                pd.concat([d for _, _, d in blocks], ignore_index=True).add_prefix(f"motion{outer}_")
            )
        if outer == 30:
            state = np.concatenate([state for _, state, _ in blocks])
            pieces.append(_continuation(index, events, state, units).add_prefix("follow_"))
    extra = events[["base_score"]].copy()
    extra["remaining"] = events.vanished_end_frame - events.candidate_frame
    extra["raw_offset"] = events.candidate_frame_raw - events.candidate_frame
    pieces.append(extra.add_prefix("extra_"))
    motion = pd.concat(pieces + directions, axis=1)
    if contact_timing:
        extra = timing_features(index, events, motion, units, workers=workers)
        return pd.concat([motion, extra], axis=1)
    return motion
