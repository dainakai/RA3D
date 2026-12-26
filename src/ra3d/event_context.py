"""Measure contact geometry and nearby alternatives after correcting the event center."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import GEOMETRY_COLUMNS, KEY_COLUMNS, Units
from .contact_timing import TIMING_FEATURES
from .io import require_columns, require_integer

# Each entry gives independent bounds on frames, XY distance and depth.
NEIGHBORHOODS = {"close": [3, 200, 600], "near": [5, 350, 1500], "related": [9, 600, 2200]}
CONTEXT_RECIPE = {"neighborhoods": NEIGHBORHOODS, "refinement_inputs": 300, "context_inputs": 61}


def _contact_checks(events, motion, units):
    """Evaluate the existing line fits at the new time, in calibrated micrometers."""
    dt = (events.candidate_frame - events.candidate_frame_before_refinement).to_numpy()
    spatial = events[GEOMETRY_COLUMNS].to_numpy(float)
    shift = spatial - events[[k + "_before_refinement" for k in GEOMETRY_COLUMNS]].to_numpy(float)
    width = units.image_size_px * units.pixel_pitch_um
    x, y = spatial[:, :2].T
    edge = np.minimum.reduce([x, y, width - x, units.height_um - y])
    result = {
        "time_step": dt,
        "absolute_time_step": abs(dt),
        "time_to_end": events.vanished_end_frame.to_numpy() - events.candidate_frame.to_numpy(),
        "xy_step": np.linalg.norm(shift[:, :2], axis=1),
        "z_step": abs(shift[:, 2]),
        "edge_distance": edge,
    }

    def vector(span, name):
        return motion[[f"motion{span}_{name}_{axis}" for axis in "xyz"]].to_numpy(float)

    for span in (16, 30):
        radius = (
            0.5 * (motion[f"fit{span}_vanished_diameter"] + motion[f"fit{span}_survivor_diameter"]).to_numpy()
        )
        prefix = f"fit{span}_"
        child_velocity = vector(span, "child_velocity")
        velocity = child_velocity + vector(span, "velocity_change")
        child = vector(span, "child_offset") + dt[:, None] * child_velocity - shift
        center = vector(span, "center_offset") + dt[:, None] * velocity - shift
        separation = vector(span, "separation") + dt[:, None] * vector(span, "approach")
        result[prefix + "edge_over_radius"] = edge / (radius + 1e-6)
        for label, delta in (("child", child), ("center", center), ("disagreement", child - center)):
            name = prefix + label
            xy = np.hypot(delta[:, 0], delta[:, 1])
            result[name + "_xy"] = xy
            result[name + "_z"] = abs(delta[:, 2])
            result[name + "_xy_over_radius"] = xy / (radius + 1e-6)
        for axes, label in ((2, "xy"), (3, "xyz")):
            name = prefix + label
            gap = np.linalg.norm(separation[:, :axes], axis=1) - radius
            delay = dt - motion[f"motion{span}_{label}_contact_time"].to_numpy()
            result[name + "_gap"] = gap
            result[name + "_absolute_gap"] = abs(gap)
            result[name + "_relative_gap"] = abs(gap) / (radius + 1e-6)
            result[name + "_delay"] = delay
            result[name + "_absolute_delay"] = abs(delay)
    return pd.DataFrame(result)


def _competitors(events):
    """Compare proposal scores only. The final classifier has not run at this point."""
    points = events[["candidate_frame", *GEOMETRY_COLUMNS]].to_numpy(float)
    a = events.vanished_track_id.to_numpy()
    b = events.survivor_track_id.to_numpy()
    # The circumscribed radius covers the maximum allowed frame, radial XY and Z
    # deviations independently. The exact inclusive test below removes excess pairs.
    t, xy, z = NEIGHBORHOODS["related"]
    tree = cKDTree(points / [t, xy, xy, z])
    i, j = tree.query_pairs(2.0, output_type="ndarray").T
    dt, dx, dy, dz = abs(points[i] - points[j]).T
    distance = np.hypot(dx, dy)
    related = (a[i] == a[j]) | (a[i] == b[j]) | (b[i] == a[j]) | (b[i] == b[j])
    result = {}
    for label, (frames, radius, depth) in NEIGHBORHOODS.items():
        select = (dt <= frames) & (distance <= radius) & (dz <= depth)
        if label == "related":
            select &= related
        left, right = i[select], j[select]
        result[label + "_count"] = np.bincount(np.r_[left, right], minlength=len(points))
        for column in ("score", "base_score"):
            scores = events[column].to_numpy(float)
            best = np.zeros(len(points))
            np.maximum.at(best, left, scores[right])
            np.maximum.at(best, right, scores[left])
            result[label + "_" + column] = best
            result[label + "_" + column + "_margin"] = scores - best
    return pd.DataFrame(result)


def contextual_features(events, motion, units=Units(), *, contact_timing=False):
    """Append 46 consistency and 15 competition inputs without changing a proposal."""
    if not events.index.equals(motion.index):
        raise ValueError("Refined proposals and motion rows must be aligned")
    if "synth_seed" in events and events.synth_seed.nunique(dropna=False) > 1:
        raise ValueError("Compare proposals within one scene at a time")
    require_integer(events, [*KEY_COLUMNS, "candidate_frame_before_refinement", "vanished_end_frame"])
    require_columns(
        events,
        [*GEOMETRY_COLUMNS, *(k + "_before_refinement" for k in GEOMETRY_COLUMNS), "score", "base_score"],
        finite=True,
    )
    if contact_timing:
        # The additional evidence trains coordinate regressors only. Keep
        # the classifier's feature layout identical across both recipes.
        count = CONTEXT_RECIPE["refinement_inputs"]
        if list(motion.columns[count:]) != TIMING_FEATURES:
            raise ValueError("Unexpected contact timing features")
        motion = motion.iloc[:, :count]
    if motion.shape[1] != CONTEXT_RECIPE["refinement_inputs"]:
        raise ValueError("Expected the complete signed motion feature table")
    motion = motion.reset_index(drop=True)
    checks = _contact_checks(events, motion, units).add_prefix("check_")
    rivals = _competitors(events).add_prefix("rival_")
    return pd.concat([motion, checks, rivals], axis=1)
