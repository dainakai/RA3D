"""Compare possible first-child times against the observed trajectory and both incoming tracks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import SafetensorError
from safetensors.numpy import load

from .io import require_columns, require_integer
from .numeric_trees import NumericForest
from .triplet_offsets import _contact_velocity

RADIUS = 8
CONTEXT = 4
LIMIT_XY = 700.0
_STEPS = np.arange(-RADIUS, RADIUS + 1)
_WINDOW = np.arange(-RADIUS - CONTEXT, RADIUS + CONTEXT + 1)
_REUSE = (
    "raw_lag",
    "raw_same_small",
    "raw_new_child",
    "raw_ratio",
    "raw_large",
    "raw_relative_abs",
    "raw_volume_abs",
    "raw_xy_gap",
    "raw_xyz_gap",
    "raw_gain",
    "raw_c_velocity_xy",
    "raw_velocity_gap_xy",
    "raw_child_residual_xy",
    "raw_residual_xy",
    "q_prior",
    "q_sum",
    "q_gap",
    "q_ahead_score",
    "q_behind_score",
    "q_follow_score",
    "q_precede_score",
    "fit12_volume_abs",
    "fit12_center_xy",
    "fit12_momentum_xy",
    "fit12_parent_gap_xy",
    "fit12_child_xy_mad",
    "fit12_child_diameter_mad",
    "fit26_volume_abs",
    "fit26_center_xy",
    "fit26_momentum_xy",
)
_TIMES = (
    "2_contact",
    "3_contact",
    "2_closest",
    "3_closest",
    "split_mean",
    "split_best",
)


def _observed(index, events, units, velocity):
    """Locate exact observation keys within twelve frames of the nominated child."""
    groups = index.find(events.child_track_id.to_numpy(np.int64))[:, None]
    start = events.candidate_frame.to_numpy(np.int64)[:, None]
    # Clip the relative offsets first so high integer frame IDs stay exact.
    offset = np.clip(_WINDOW, index.frames.min() - start, index.frames.max() - start)
    frames = start + offset
    rows = np.minimum(index.lower_bound(groups, frames), index.ends[groups])
    seen = (offset == _WINDOW) & (index.frames[rows] == frames) & (rows >= index.starts[groups])
    center = RADIUS + CONTEXT
    if not seen[:, center].all():
        raise ValueError("Missing observed child for onset estimation")
    diameter = index.diameter[rows] * units.pixel_pitch_um
    position = index.points[rows, :2] * units.pixel_pitch_um
    origin = position[:, center]
    residual = position - origin[:, None] - _WINDOW[None, :, None] * velocity[:, None, :]
    return seen, diameter, origin, residual


def _displacement(rows, at, step, velocity, residual, before, after):
    """Use observed XY if present, interpolate inside gaps and extrapolate from one side at ends."""
    width = residual.shape[1]
    left = before[rows, at]
    right = after[rows, at]
    lo = left.clip(min=0)
    hi = right.clip(max=width - 1)
    weight = np.where(left < 0, 1.0, np.where(right == width, 0.0, (at - lo) / np.maximum(1, hi - lo)))
    previous = residual[rows, lo]
    correction = previous + weight[:, None] * (residual[rows, hi] - previous)
    travel = velocity[rows] * step[:, None] + correction
    distance = np.linalg.norm(travel, axis=1)
    travel *= np.minimum(1.0, LIMIT_XY / np.maximum(distance, 1.0))[:, None]
    fields = dict(
        missing_before=at - left,
        missing_after=right - at,
        travel=distance,
        deviation=np.linalg.norm(correction, axis=1),
        speed=np.linalg.norm(velocity[rows], axis=1),
    )
    return travel, fields


def _changes(rows, at, diameter, seen, residual, before, after, parent, child, gain):
    """Contrast the last incoming measurement with the first outgoing one, including gaps."""
    left = before[rows, at - 1]
    right = after[rows, at]
    has_left = left >= 0
    has_right = right < seen.shape[1]
    lo = left.clip(min=0)
    hi = right.clip(max=seen.shape[1] - 1)
    pre = diameter[rows, lo]
    post = diameter[rows, hi]
    fields = dict(
        pre=np.where(has_left, (pre - parent) / gain, np.nan),
        post=np.where(has_right, (post - child) / gain, np.nan),
        relative_gain=np.where(has_left & has_right, (post - pre) / gain, np.nan),
        jump=np.where(
            has_left & has_right,
            np.linalg.norm(residual[rows, hi] - residual[rows, lo], axis=1),
            np.nan,
        ),
    )
    for shift in range(-2, 3):
        pos = at + shift
        valid = seen[rows, pos]
        pair = valid & seen[rows, pos - 1]
        current = residual[rows, pos]
        first = current - residual[rows, pos - 1]
        bend = residual[rows, pos + 1] + residual[rows, pos - 1] - 2 * current
        fields[f"size{shift}"] = np.where(valid, (diameter[rows, pos] - parent) / gain, np.nan)
        fields[f"step{shift}"] = np.where(pair, np.linalg.norm(first, axis=1), np.nan)
        fields[f"bend{shift}"] = np.where(pair & seen[rows, pos + 1], np.linalg.norm(bend, axis=1), np.nan)
    for name, offset in [("before", -CONTEXT), ("after", 0)]:
        pos = at[:, None] + (np.arange(CONTEXT) + offset)
        valid = seen[rows[:, None], pos]
        count = valid.sum(axis=1)
        avg = np.where(valid, diameter[rows[:, None], pos], 0.0).sum(axis=1) / count.clip(min=1)
        fields[name + "_mean"] = np.where(count, (avg - parent) / gain, np.nan)
        fields[name + "_count"] = count
    fields["mean_gain"] = fields["after_mean"] - fields["before_mean"]
    return fields


def onset_features(index, events, motion, units, last_frame):
    """One feature row per admissible time, ordered by triplet then signed frame offset."""
    start = events.candidate_frame.to_numpy(np.int64)
    lag = start - events.parent_frame.to_numpy(np.int64)
    if len(events) != len(motion) or (lag <= 0).any() or (start > last_frame).any():
        raise ValueError("Invalid onset observations or frame bounds")
    velocity = _contact_velocity(motion)[0]
    seen, d, origin, residual = _observed(index, events, units, velocity)
    positions = np.arange(len(_WINDOW))
    before = np.maximum.accumulate(np.where(seen, positions, -1), axis=1)
    high = np.where(seen, positions, len(_WINDOW))
    after = np.minimum.accumulate(high[:, ::-1], axis=1)[:, ::-1]
    rows, columns = np.nonzero((lag[:, None] + _STEPS > 0) & (_STEPS <= (last_frame - start)[:, None]))
    step = _STEPS[columns]
    at = step + RADIUS + CONTEXT

    def raw(key):
        return motion[key].to_numpy(float)[rows]

    fields = {key: raw(key) for key in _REUSE}
    for span in ("fit12", "fit26"):
        for name in _TIMES:
            key = f"{span}_{name}"
            fields[key] = raw(key) - step
        for name in ("split_gain", "split_spread"):
            key = f"{span}_{name}"
            fields[key] = raw(key)
    for role in ("a", "b"):
        fields["end_" + role] = raw(f"raw_{role}_to_end") - step
    fields.update(shift=step, abs_shift=abs(step), time_after_parent=step + lag[rows])
    displacement, travel = _displacement(rows, at, step, velocity, residual, before, after)
    fields.update(travel)
    small, large = raw("raw_small"), raw("raw_large")
    child = np.cbrt(small**3 + large**3)
    parent = np.where(raw("raw_same_small") > 0, small, large)
    fields.update(
        _changes(
            rows,
            at,
            d,
            seen,
            residual,
            before,
            after,
            parent,
            child,
            np.maximum(child - parent, 2.0),
        )
    )
    if list(fields) != ONSET_FEATURES:
        raise ValueError("Unexpected onset feature order")
    return (
        pd.DataFrame(fields, dtype="float32"),
        rows,
        step,
        origin[rows] + displacement,
    )


MIN_SCORE = 0.01
MAX_EXACT = 0.99
MIN_ADVANCE = 3
MIN_MARGIN = 0.25
_BLOCK = 4096


ONSET_COLUMNS = ["prior_contact_frame", "prior_contact_x_um", "prior_contact_y_um", "onset_margin"]
ONSET_FEATURES = [
    *_REUSE,
    *[f"{span}_{key}" for span in ("fit12", "fit26") for key in (*_TIMES, "split_gain", "split_spread")],
    "end_a",
    "end_b",
    "shift",
    "abs_shift",
    "time_after_parent",
    "missing_before",
    "missing_after",
    "travel",
    "deviation",
    "speed",
    "pre",
    "post",
    "relative_gain",
    "jump",
    *[f"{key}{shift}" for shift in range(-2, 3) for key in ("size", "step", "bend")],
    "before_mean",
    "before_count",
    "after_mean",
    "after_count",
    "mean_gain",
]
ONSET_PARAMS = dict(
    max_iter=140,
    max_leaf_nodes=19,
    min_samples_leaf=35,
    learning_rate=0.09,
    l2_regularization=2.0,
    early_stopping=False,
    random_state=926,
)
ONSET_LABEL = dict(
    time_scale_frames=10,
    xy_limit_um=LIMIT_XY,
    depth_scale_um=1500.0,
    depth_limit_um=750.0,
    path_limit_um=150.0,
    weight_floor=0.2,
)
ONSET_FILE = "onset.safetensors"


def onset_manifest(detector, checksum):
    config = detector.config
    if config["schema"] != "ra3d.triplets.v6":
        raise ValueError("Onset estimation requires a v6 triplet model trained with --verify-delays")
    augmentation = config["motion"]["recipe"]["augmentation"]
    return dict(
        format="ra3d.triplet-onset.v1",
        model_sha256=detector.model_sha256,
        weights_sha256=checksum,
        training_scenes=config["training_scenes"],
        features=ONSET_FEATURES,
        recipe=dict(
            parameters=ONSET_PARAMS,
            label=ONSET_LABEL,
            radius_frames=RADIUS,
            context_frames=CONTEXT,
            minimum_score=MIN_SCORE,
            maximum_exact_score=MAX_EXACT,
            minimum_advance_frames=MIN_ADVANCE,
            minimum_margin=MIN_MARGIN,
            augmentation={key: augmentation[key] for key in ("seed", "perturbations", "weights")},
            supervision="exact_first_child_frame_from_omitted_recording",
            position="bounded_interpolated_child_track_xy",
        ),
    )


def decode_onset(payload):
    try:
        tensors = load(payload)
    except SafetensorError as exc:
        raise ValueError("Invalid numeric onset model") from exc
    model = NumericForest(tensors, "step", ONSET_FEATURES, ONSET_PARAMS)
    if tensors:
        raise ValueError("Unexpected onset tensors")
    return model


@dataclass(frozen=True)
class TripletOnset:
    model: NumericForest
    manifest: dict

    @classmethod
    def read(cls, directory, detector):
        directory = Path(directory)
        manifest = json.loads((directory / "onset.json").read_bytes())
        payload = (directory / ONSET_FILE).read_bytes()
        if manifest != onset_manifest(detector, hashlib.sha256(payload).hexdigest()):
            raise ValueError("Triplet onset model, recipe or weights checksum mismatch")
        return cls(decode_onset(payload), manifest)


def validate_onset(events):
    """Keep the original contact attached to its corrected standalone triplet."""
    if not any(key in events for key in ONSET_COLUMNS):
        return
    require_columns(events, [*ONSET_COLUMNS, "child_frame", "exact_frame_score"], name="onset evidence")
    require_integer(events, ["prior_contact_frame"], name="onset evidence")
    require_columns(events, ONSET_COLUMNS[1:3], finite=True, name="onset evidence")
    current = events.candidate_frame
    prior = events.prior_contact_frame
    margin = events.onset_margin
    # Onset runs before optional duplicate ranking, which can lower a score below MIN_SCORE.
    score = events.score
    if "rank_before_competition" in events:
        require_columns(events, ["score_before_competition"], finite=True, name="onset evidence")
        score = events.score_before_competition
        if not score.between(events.score, 1).all():
            raise ValueError("Invalid triplet score before duplicate ranking")
    checked = margin.notna()
    moved = current != prior
    if (
        (prior <= events.parent_frame).any()
        or ((current - events.child_frame).abs() > RADIUS).any()
        or (checked & ~margin.between(0, 1)).any()
        or (checked & ((score < MIN_SCORE) | (events.exact_frame_score >= MAX_EXACT))).any()
        or (moved & (~checked | (margin <= MIN_MARGIN) | (current - prior < MIN_ADVANCE))).any()
        or (
            ~moved & ((events.x_um != events.prior_contact_x_um) | (events.y_um != events.prior_contact_y_um))
        ).any()
    ):
        raise ValueError("Inconsistent triplet onset evidence")


def adjust_onset(events, motion, index, units, last_frame, onset, *, accelerator=None):
    """Change the estimated contact, preserving every observation, order and event score."""
    if len(events) != len(motion):
        raise ValueError("Expected one onset input per retained triplet")
    observed = events.child_frame.to_numpy(np.int64)
    prior = events.candidate_frame.to_numpy(np.int64)
    rows = np.flatnonzero(
        (events.score.to_numpy() >= MIN_SCORE)
        & (events.exact_frame_score.to_numpy() < MAX_EXACT)
        & ((last_frame - prior) >= MIN_ADVANCE)
    )
    result = events.copy()
    coords = ["x_um", "y_um"]
    frame = prior.copy()
    xy = events[coords].to_numpy(float, copy=True)
    margin = np.full(len(events), np.nan)
    proposals = 0
    for start in range(0, len(rows), _BLOCK):
        take = rows[start : start + _BLOCK]
        children = events.iloc[take].copy()
        children["candidate_frame"] = observed[take]
        x, r, t, pos = onset_features(index, children, motion.iloc[take], units, last_frame)
        scores = onset.model.predict_proba(x, accelerator=accelerator)[:, 1]
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Invalid onset scores")
        proposals += len(r)
        # Each child's current and winning frames must be among the legal shifts.
        width = 2 * RADIUS + 1
        offsets = np.full((len(take), width), -1, np.int64)
        offsets[r, t + RADIUS] = np.arange(len(r))
        current = prior[take] - observed[take] + RADIUS
        if ((current < 0) | (current >= width)).any():
            raise ValueError("Prior frame outside the onset window")
        local = np.arange(len(take))
        old = offsets[local, current]
        if (old < 0).any():
            raise ValueError("Missing prior contact in the onset window")
        grid = np.full(offsets.shape, -np.inf)
        grid[r, t + RADIUS] = scores
        best = offsets[local, grid.argmax(axis=1)]
        diff = scores[best] - scores[old]
        margin[take] = diff
        use = (t[best] - t[old] >= MIN_ADVANCE) & (diff > MIN_MARGIN)
        which = take[use]
        frame[which] = observed[which] + t[best[use]]
        xy[which] = pos[best[use]]
    if not np.isfinite(xy).all():
        raise ValueError("Invalid onset position")
    result["prior_contact_frame"] = prior
    result["prior_contact_x_um"] = events.x_um
    result["prior_contact_y_um"] = events.y_um
    result["onset_margin"] = margin
    result["candidate_frame"] = frame
    result[coords] = xy
    return result, dict(
        **onset.manifest, checked=len(rows), proposals=proposals, moved=int(np.count_nonzero(prior != frame))
    )
