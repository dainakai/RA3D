"""Verify mergers when the observed child may have traveled since contact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from ._core.matching import candidate_truth_adjacency
from .numeric_trees import NumericForest
from .triplet_motion import MOTION_LABEL
from .triplet_offsets import OFFSET_RECIPE, _contact_velocity

DELAY_RULE = dict(
    frames=[1, 2],
    label=dict(MOTION_LABEL, frame_tolerance=0),
    speed_limit_um_per_frame=OFFSET_RECIPE["xy_tolerance_um"],
    xy_limit_um=OFFSET_RECIPE["xy_tolerance_um"],
    projection="child_or_volume_weighted_parents_or_step_after_parent",
)


def delayed_matches(children, features, truth, targets):
    """Return only new positives. Keep depth fixed and move XY back from the child."""
    added = np.zeros(len(children), dtype=bool)
    if not len(children) or not len(truth):
        return added
    frames = children.candidate_frame.to_numpy(np.int64)
    gaps = frames - children.parent_frame.to_numpy(np.int64)
    xy = children[["x_um", "y_um"]].to_numpy(float)
    depth = children.z_um.to_numpy(float)
    velocity, _ = _contact_velocity(features)
    limit = DELAY_RULE["xy_limit_um"]
    for delay in DELAY_RULE["frames"]:
        rows = np.flatnonzero((gaps > delay) & (targets == 0) & ~added)
        if not len(rows):
            continue
        travel = velocity[rows] * delay
        travel *= (limit / np.maximum(limit, np.hypot(*travel.T)))[:, None]
        x, y = (xy[rows] - travel).T
        moved = pd.DataFrame(dict(candidate_frame=frames[rows] - delay, x_um=x, y_um=y, z_um=depth[rows]))
        graph = candidate_truth_adjacency(moved, truth, **DELAY_RULE["label"])
        added[rows[list(graph)]] = True
    return added


@dataclass
class DelayedVerifier:
    """Share the motion inputs and average log odds before ranking and suppression."""

    original: HistGradientBoostingClassifier | NumericForest
    delayed: HistGradientBoostingClassifier | NumericForest

    def __post_init__(self):
        if tuple(self.original.feature_names_in_) != tuple(self.delayed.feature_names_in_):
            raise ValueError("Delayed verifier expects different features")

    @property
    def feature_names_in_(self):
        return self.original.feature_names_in_

    def predict_proba(self, features, *, accelerator=None):
        def logits(model):
            if isinstance(model, NumericForest):
                return model.decision_function(features, accelerator=accelerator)
            return model.decision_function(features)

        # Inverting probabilities would lose information when a score rounds to 0 or 1.
        p = expit(0.5 * (logits(self.original) + logits(self.delayed)))
        return np.column_stack((1.0 - p, p))
