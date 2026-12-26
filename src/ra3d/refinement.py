"""Refine event positions after pair selection, before fitting the final event classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ._core.matching import candidate_truth_adjacency
from .config import GEOMETRY_COLUMNS
from .numeric_trees import predict_regressors
from .io import require_columns, require_integer

COORDINATES = ["candidate_frame", *GEOMETRY_COLUMNS]
GATES = {"frame_tolerance": 14, "xy_tolerance_um": 1100.0, "z_tolerance_um": 5000.0}
LIMITS = dict(candidate_frame=10, x_um=900.0, y_um=900.0, z_um=3000.0)
REFINEMENT_RECIPE = {"training_gate": GATES, "correction_limits": LIMITS, "loss": "weighted_squared_error"}


def refinement_rows(proposals, features, truth):
    """Build residual targets under a broad training gate. Evaluation tolerances remain unchanged."""
    if len(features) != len(proposals):
        raise ValueError("Expected one feature row per event")
    require_integer(truth, ["frame"], name="truth")
    require_columns(truth, GEOMETRY_COLUMNS, name="truth", finite=True)
    require_columns(proposals, [*COORDINATES, "base_score"], name="proposals", finite=True)
    truth = truth.reset_index(drop=True)
    if "collision_event_id" not in truth:
        truth = truth.assign(collision_event_id=np.arange(len(truth)))
    neighbors = candidate_truth_adjacency(proposals.reset_index(drop=True), truth, **GATES)
    if not neighbors:
        raise ValueError("No training events are close enough for coordinate refinement")
    rows = np.array(list(neighbors), dtype=np.int64)
    # Each proposal uses its closest truth by the existing normalized 3D cost.
    # Several proposals can observe one merger. Normalize their joint weight.
    target = np.array([choices[0] for choices in neighbors.values()], dtype=np.int64)
    actual = truth.iloc[target][["frame", *GEOMETRY_COLUMNS]].to_numpy(float)
    current = proposals.iloc[rows][COORDINATES].to_numpy(float)
    weight = np.sqrt(np.clip(proposals.base_score.to_numpy(float)[rows], 0.01, 1.0))
    weight /= np.bincount(target, weights=weight)[target]
    weight /= weight.mean()
    return features.iloc[rows], actual - current, weight


def fit_refinement(parts, scenes):
    """Fit four coordinate regressions from the explicitly selected training scenes."""
    blocks, targets, weights = zip(*(parts[s] for s in scenes), strict=True)
    features = pd.concat(blocks, ignore_index=True)
    delta = np.concatenate(targets)
    weight = np.concatenate(weights)
    # Reduce the influence of broad-gate assignments far from the initial estimate.
    weight /= np.sqrt(
        1
        + (delta[:, 0] / 7) ** 2
        + (np.hypot(delta[:, 1], delta[:, 2]) / 400) ** 2
        + (delta[:, 3] / 1500) ** 2
    )
    weight /= weight.mean()
    models = {}
    for column, key in enumerate(COORDINATES):
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=120,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=4.0,
            learning_rate=0.07,
            early_stopping=False,
            random_state=519 + column,
        )
        models[key] = model.fit(features, delta[:, column], sample_weight=weight)
    return models


def refine_events(proposals, features, models, *, frame_range):
    """Correct time and XYZ while preserving raw proposal identifiers and the first correction."""
    if len(features) != len(proposals):
        raise ValueError("Expected one feature row per event")
    if any(f"{key}_before_refinement" in proposals for key in COORDINATES):
        raise ValueError("Event coordinates have already been refined")
    first, last = frame_range
    if first > last:
        raise ValueError("Invalid observed frame range")
    result = proposals.copy()
    corrections = predict_regressors(models, COORDINATES, features)
    for key in COORDINATES:
        result[f"{key}_before_refinement"] = proposals[key]
        step = np.asarray(corrections[key], dtype=float)
        if step.shape != (len(proposals),) or not np.isfinite(step).all():
            raise ValueError(f"Invalid event refinement for {key}")
        value = proposals[key].to_numpy(float) + np.clip(step, -LIMITS[key], LIMITS[key])
        if key == "candidate_frame":
            # A proposal near the first or last frame can otherwise point outside
            # the recording. Preserve the unconstrained estimate for diagnostics.
            rounded = np.rint(value).astype(np.int64)
            result["candidate_frame_unclipped"] = rounded
            result[key] = np.clip(rounded, first, last)
        else:
            result[key] = value
    return result
