"""Vectorized trajectory features. See feature_primitives and kinematics for scalar definitions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .windows import TrackIndex, median, ordered_blocks
from .kinematics import Z_WEIGHT


def _diameters(index, v, s, frame, pitch):
    # These are observation counts, unlike the fixed time window for motion.
    def sample(groups, before):
        start = index.lower_bound(groups, frame - 1 if before else frame + 1)
        ix = start[:, None] + (np.arange(-10, 0) if before else np.arange(20))
        keep = (ix >= index.starts[groups, None]) & (ix <= index.ends[groups, None])
        ix = np.clip(ix, 0, len(index.diameter) - 1)
        diameter = median(index.diameter[ix] * pitch, keep)
        times = index.frames[ix]
        first = np.where(keep, times, np.inf).min(axis=1)
        last = np.where(keep, times, -np.inf).max(axis=1)
        first[~np.isfinite(first)] = np.nan
        last[~np.isfinite(last)] = np.nan
        return diameter, keep.sum(axis=1), first, last

    a, na, a0, a1 = sample(v, True)
    b, nb, b0, b1 = sample(s, True)
    post, npost, post0, post1 = sample(s, False)
    large, small = np.fmax(a, b), np.fmin(a, b)
    expected = (a**3 + b**3) ** (1 / 3)
    residual = (expected**3 - post**3) / expected**3
    growth = expected - large
    return {
        "pre_diameter_vanished_um": a,
        "pre_diameter_survivor_um": b,
        "pre_diameter_large_um": large,
        "pre_diameter_small_um": small,
        "post_diameter_um": post,
        "pre_diameter_vanished_n": na,
        "pre_diameter_survivor_n": nb,
        "post_diameter_n": npost,
        "pixel_pitch_um": pitch,
        "pre_window_start_frame": np.fmin(a0, b0),
        "pre_window_end_frame": np.fmax(a1, b1),
        "post_window_start_frame": post0,
        "post_window_end_frame": post1,
        "post_over_large": post / large,
        "post_over_expected": post / expected,
        "post_minus_large": post - large,
        "post_minus_expected": post - expected,
        "volume_resid_frac": abs(residual),
        "signed_volume_resid_frac": residual,
        "small_large_ratio": small / large,
        "expected_growth_um": growth,
        "growth_fraction_of_expected": (post - large) / np.where(abs(growth) > 1e-9, growth, np.nan),
        "pre_n_min": np.minimum(na, nb),
    }


def _kinematics(index, v, s, frame, positions, velocities, candidates):
    times = frame[:, None] + np.arange(-10, 0)

    def lookup(groups):
        ix = index.lower_bound(groups[:, None], times)
        ix = np.minimum(ix, index.ends[groups, None])
        return ix, index.frames[ix] == times

    a, va = lookup(v)
    b, vb = lookup(s)
    both = va & vb
    count = both.sum(axis=1)
    # Compact the common observations, preserving real timestamps for slopes.
    order = np.argsort(~both, axis=1, kind="stable")

    def pack(values):
        return np.take_along_axis(values, order, axis=1)

    valid = np.arange(10) < count[:, None]
    f = pack(times)
    a, b = pack(a), pack(b)
    delta = positions[a] - positions[b]
    speed = velocities[a] - velocities[b]
    xy = np.hypot(delta[:, :, 0], delta[:, :, 1])
    # A one-ulp difference between np.hypot and math.hypot can flip the
    # discrete "moving apart" count for nearly parallel paths. Re-evaluate
    # only the ambiguous adjacent observations with the scalar definition.
    tied = valid[:, 1:] & (abs(np.diff(xy, axis=1)) <= 4 * np.spacing(xy[:, 1:]))
    if tied.any():
        close = np.zeros_like(valid)
        close[:, 1:] |= tied
        close[:, :-1] |= tied
        xy[close] = [math.hypot(x, y) for x, y in delta[close, :2]]
    z = abs(delta[:, :, 2])
    delta[:, :, 2] *= Z_WEIGHT
    speed[:, :, 2] *= Z_WEIGHT
    eff = np.sqrt(np.sum(delta**2, axis=2))
    row = np.arange(len(count))
    last = np.maximum(count - 1, 0)
    tail = valid & (np.arange(10) >= (count - 4)[:, None])

    def first_value(values):
        return np.where(count, values[:, 0], np.nan)

    def last_value(values):
        return np.where(count, values[row, last], np.nan)

    def window_statistics(mask):
        # The compacted observations have common times for XY, Z and weighted
        # distance. Center these times once for each of the two fitting windows.
        n = mask.sum(axis=1)
        divisor = np.maximum(n, 1)

        def center(x):
            avg = np.where(mask, x, 0).sum(axis=1) / divisor
            return np.where(mask, x - avg[:, None], 0.0)

        x = center(f)
        variance = np.where(n >= 2, (x * x).sum(axis=1), np.nan)
        active = mask[:, 1:] & mask[:, :-1]
        pairs = np.where(n >= 2, n - 1, np.nan)

        def slope(values):
            return (x * center(values)).sum(axis=1) / variance

        def increasing(rises):
            return (rises & active).sum(axis=1) / pairs

        return slope, increasing

    slope, increasing = window_statistics(valid)
    tail_slope, tail_increasing = window_statistics(tail)

    result = {
        "pre_kin_both_count": count,
        "pre_kin_first_offset": frame - first_value(f),
        "pre_kin_last_offset": frame - last_value(f),
        "pre_kin_span_frames": last_value(f) - first_value(f),
    }
    event_xy = candidates.xy_dist_um.to_numpy(float)
    event_eff = candidates.effective_distance_um.to_numpy(float)
    fallback = np.sqrt(event_xy**2 + (Z_WEIGHT * candidates.z_dist_um.to_numpy(float)) ** 2)
    event_eff = np.where(np.isfinite(event_eff), event_eff, fallback)
    for name, values, event in (("eff", eff, event_eff), ("xy", xy, event_xy), ("z", z, None)):
        prefix = "pre_" + name + "_"
        first, end = first_value(values), last_value(values)
        result[prefix + "first_um"] = first
        result[prefix + "last_um"] = end
        result[prefix + "last_minus_first_um"] = end - first
        result[prefix + "slope_um_frame"] = slope(values)
        if name == "z":
            continue
        low = np.where(count, np.where(valid, values, np.inf).min(axis=1), np.nan)
        result[prefix + "min_um"] = low
        result[prefix + "max_um"] = np.where(count, np.where(valid, values, -np.inf).max(axis=1), np.nan)
        result[prefix + "tail_slope_um_frame"] = tail_slope(values)
        rises = np.diff(values, axis=1) > 0
        result[prefix + "increase_fraction"] = increasing(rises)
        result[prefix + "tail_increase_fraction"] = tail_increasing(rises)
        result[prefix + "event_minus_last_um"] = event - end
        result[prefix + "event_minus_min_um"] = event - low
        axes = 2 if name == "xy" else 3
        dot = np.sum(delta[:, :, :axes] * speed[:, :, :axes], axis=2)
        closing = np.divide(-dot, values, out=np.zeros_like(dot), where=values > 1e-9)
        result[f"pre_closing_{name}_last_um_frame"] = last_value(closing)
        result[f"pre_closing_{name}_median_um_frame"] = median(closing, valid)
    return result


def trajectory_features(candidates, tracks, units, progress, *, workers=1):
    index = TrackIndex(tracks)
    scale = np.array([units.pixel_pitch_um, units.pixel_pitch_um, units.slice_spacing_um])
    positions = index.points * scale
    velocities = index.velocities() * scale

    def part(start):
        block = candidates.iloc[start : start + 16384]
        v = index.find(block.vanished_track_id.to_numpy(np.int64))
        s = index.find(block.survivor_track_id.to_numpy(np.int64))
        frame = block.candidate_frame.to_numpy(np.int64)
        out = _diameters(index, v, s, frame, units.pixel_pitch_um)
        out.update(_kinematics(index, v, s, frame, positions, velocities, block))
        return pd.DataFrame(out)

    parts = []
    starts = range(0, max(1, len(candidates)), 16384)
    for start, block in zip(starts, ordered_blocks(part, starts, workers), strict=True):
        parts.append(block)
        if progress:
            progress({"stage": "static_features", "rows": start + len(block), "total": len(candidates)})
    return pd.concat(parts, ignore_index=True)
