"""Infer when a continuing track changes from the incoming parent to the outgoing child."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core.windows import ordered_blocks
from .config import GEOMETRY_COLUMNS

_HALF_WIDTH = 8
_OFFSETS = np.arange(-_HALF_WIDTH, _HALF_WIDTH + 1)
_MIN_SAMPLES = 3
_FIT_SPANS = (16, 30)
_CHANNELS = ("xy", "z", "diameter", "joint")
_STATISTICS = ("mean", "spread", "peak", "gain", "best", "gain_at_zero")
_COVERAGE = [
    f"seen_{track}_{statistic}"
    for track in ("parent", "continuing", "pair")
    for statistic in ("last_pre", "first_post", "near_count")
] + ["seen_xy_gap", "seen_xy_abs_gap", "seen_z_gap", "seen_joint_gap"]
_EXTRA = [
    "left",
    "right",
    "delta_pre",
    "delta_post",
    "minimum_pre",
    "minimum_post",
    "center_x",
    "center_y",
    "center_z",
    "child_x",
    "child_y",
    "child_z",
    "xy_delay",
    "xyz_delay",
]
_SPLITS = [f"{channel}_{statistic}" for channel in _CHANNELS for statistic in _STATISTICS]
TIMING_FEATURES = _COVERAGE + [f"timing{span}_{key}" for span in _FIT_SPANS for key in (_SPLITS + _EXTRA)]
TIMING_RECIPE = {
    "half_width": _HALF_WIDTH,
    "minimum_observations": _MIN_SAMPLES,
    "fit_spans": list(_FIT_SPANS),
    "features": TIMING_FEATURES,
}


def timing_columns(config, *, enabled):
    """Check the fitted recipe independently of the final classifier's inputs."""
    if enabled:
        if config.get("contact_timing") != TIMING_RECIPE:
            raise ValueError("Unsupported contact timing recipe")
        return TIMING_FEATURES
    if "contact_timing" in config:
        raise ValueError("Unexpected contact timing in a legacy model")
    return []


def _observations(index, events, units, track="survivor_track_id"):
    """Use exact frame keys, keeping padding and missing observations masked."""
    groups = index.find(events[track].to_numpy(np.int64))[:, None]
    frames = events.candidate_frame.to_numpy(np.int64)[:, None] + _OFFSETS
    rows = np.minimum(index.lower_bound(groups, frames), index.ends[groups])
    observed = (index.frames[rows] == frames) & (rows >= index.starts[groups])
    scale = np.array([units.pixel_pitch_um, units.pixel_pitch_um, units.slice_spacing_um])
    return observed, index.points[rows] * scale, index.diameter[rows] * units.pixel_pitch_um


def _split_cost(before, after, usable):
    """Relative cost for each possible first child frame, marginalized over gaps."""
    # With every observation initially assigned to the child, moving a sample
    # to the parent adds its clipped difference in cost. A gap adds zero.
    difference = np.where(usable, np.clip(before - after, -5, 5), 0.0)
    cost = np.cumsum(difference, axis=1)[:, :-1]
    weights = np.exp(cost.min(axis=1, keepdims=True) - cost)
    weights /= weights.sum(axis=1, keepdims=True)
    times = _OFFSETS[1:]
    mean = (weights * times).sum(axis=1)
    spread = np.sqrt((weights * (times - mean[:, None]) ** 2).sum(axis=1))
    valid = usable.sum(axis=1) >= _MIN_SAMPLES
    minimum = cost.min(axis=1)
    endpoint = np.minimum(cost[:, 0], cost[:, -1])
    summaries = (
        mean,
        spread,
        weights.max(axis=1),
        (endpoint - minimum) / usable.sum(axis=1).clip(min=1),
        times[cost.argmin(axis=1)],
        cost[:, _HALF_WIDTH - 1] - minimum,
    )
    return {key: np.where(valid, value, np.nan) for key, value in zip(_STATISTICS, summaries, strict=True)}


def _coverage(parent, continuing):
    """Summarize paired observations and proximity even when a line fit is missing."""
    valid, xyz, size = parent
    observed, positions, diameter = continuing
    paired = valid & observed
    out = {}
    for label, present in [("parent", valid), ("continuing", observed), ("pair", paired)]:
        # Sentinel offsets lie outside the entire time window.
        out[f"seen_{label}_last_pre"] = np.where(present & (_OFFSETS < 0), _OFFSETS, -99).max(axis=1)
        out[f"seen_{label}_first_post"] = np.where(present & (_OFFSETS >= 0), _OFFSETS, 99).min(axis=1)
        out[f"seen_{label}_near_count"] = (present & (abs(_OFFSETS) <= 3)).sum(axis=1)

    def minimum(values):
        return np.where(paired.any(axis=1), np.where(paired, values, np.inf).min(axis=1), np.nan)

    xy_gap = np.linalg.norm(xyz[:, :, :2] - positions[:, :, :2], axis=2) - 0.5 * (size + diameter)
    dz = abs(xyz[:, :, 2] - positions[:, :, 2])
    out["seen_xy_gap"] = minimum(xy_gap)
    out["seen_xy_abs_gap"] = minimum(abs(xy_gap))
    out["seen_z_gap"] = minimum(dz)
    out["seen_joint_gap"] = minimum(np.hypot(xy_gap, dz * 0.25))
    return out


def _block(index, events, motion, units):
    observed, xyz, sizes = _observations(index, events, units)
    position = events[GEOMETRY_COLUMNS].to_numpy(float)
    times = _OFFSETS[None, :, None]
    parent_samples = _observations(index, events, units, "vanished_track_id")
    output = _coverage(parent_samples, (observed, xyz, sizes))
    for span in _FIT_SPANS:

        def vector(key):
            return motion[[f"motion{span}_{key}_{axis}" for axis in "xyz"]].to_numpy(float)

        def scalar(key):
            return motion[f"fit{span}_{key}"].to_numpy(float)

        # Recover the continuing parent from the volume-weighted center and
        # signed separation, reusing the line fits already made on raw tracks.
        center = position + vector("center_offset")
        parent = center - scalar("volume_share")[:, None] * vector("separation")
        child = position + vector("child_offset")
        child_velocity = vector("child_velocity")
        diameter = scalar("survivor_diameter")
        xy_scale = np.maximum(0.35 * units.pixel_pitch_um, 0.05 * diameter)[:, None]
        z_scale = np.maximum(0.5 * units.slice_spacing_um, 0.5 * diameter)[:, None]
        size_scale = np.maximum(0.25 * units.pixel_pitch_um, 0.06 * diameter)[:, None]

        def mismatch(origin, velocity, reference_size):
            delta = xyz - (origin[:, None, :] + times * velocity[:, None, :])
            xy = np.hypot(delta[:, :, 0], delta[:, :, 1]) / xy_scale
            z = abs(delta[:, :, 2]) / z_scale
            size = abs(sizes - reference_size[:, None]) / size_scale
            return np.log1p(xy**2), np.log1p(z**2), np.log1p(size**2)

        incoming = mismatch(parent, vector("survivor_velocity"), diameter)
        outgoing = mismatch(child, child_velocity, scalar("after_diameter"))
        usable = observed & np.isfinite(np.stack(incoming + outgoing, axis=2)).all(axis=2)
        before = incoming[0] + 0.5 * incoming[1] + 0.5 * incoming[2]
        after = outgoing[0] + 0.5 * outgoing[1] + 0.5 * outgoing[2]
        for label, pre, post in zip(_CHANNELS, (*incoming, before), (*outgoing, after), strict=True):
            summaries = _split_cost(pre, post, usable)
            for statistic, values in summaries.items():
                output[f"timing{span}_{label}_{statistic}"] = values
        prefix = f"timing{span}_"
        mean = output[prefix + "joint_mean"]
        output[prefix + "left"] = np.where(usable & (_OFFSETS < mean[:, None]), _OFFSETS, -99).max(axis=1)
        output[prefix + "right"] = np.where(usable & (_OFFSETS >= mean[:, None]), _OFFSETS, 99).min(axis=1)
        for label, cost in [("delta", before - after), ("minimum", np.minimum(before, after))]:
            for side, mask in [("pre", _OFFSETS < 0), ("post", _OFFSETS >= 0)]:
                include = usable & mask
                total = np.where(include, cost, 0.0).sum(axis=1)
                count = include.sum(axis=1)
                output[f"{prefix}{label}_{side}"] = np.where(count > 0, total / count.clip(min=1), np.nan)
        center_velocity = child_velocity + vector("velocity_change")
        for key, origin, velocity in [("center", center, center_velocity), ("child", child, child_velocity)]:
            shift = origin - position + mean[:, None] * velocity
            for axis, column in zip("xyz", shift.T, strict=True):
                output[f"{prefix}{key}_{axis}"] = column
        for key in ("xy", "xyz"):
            contact = motion[f"motion{span}_{key}_contact_time"].to_numpy(float)
            output[f"{prefix}{key}_delay"] = mean - contact
    return pd.DataFrame(output)


def timing_features(index, events, motion, units, *, workers=1):
    """Build extra regressors' inputs in bounded batches in the original proposal order."""
    if not events.index.equals(motion.index):
        raise ValueError("Proposals and signed motion rows must be aligned")
    if events.empty:
        return pd.DataFrame(columns=TIMING_FEATURES, dtype=float)

    def fit(start):
        section = slice(start, start + 4096)
        return _block(index, events.iloc[section], motion.iloc[section], units)

    blocks = list(ordered_blocks(fit, range(0, len(events), 4096), workers))
    return pd.concat(blocks, ignore_index=True)
