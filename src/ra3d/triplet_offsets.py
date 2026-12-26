"""Learn contact time and location relative to an observed child, without changing its rank."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .config import GEOMETRY_COLUMNS
from .io import require_columns, sha256
from .numeric_trees import native_predictions

_KEYS = ["candidate_frame", *GEOMETRY_COLUMNS]
_PARAMS = dict(
    max_iter=150,
    max_leaf_nodes=23,
    min_samples_leaf=18,
    learning_rate=0.08,
    l2_regularization=3.0,
    early_stopping=False,
    random_state=9,
)
_FRAME = 5
_XY = 350.0
_Z = 1500.0
_EXACT = 0.5
_BLEND_START = 10.0
_BLEND_WIDTH = 30.0
_VELOCITY_WEIGHT = 0.25
_FLOOR = 0.2
OFFSET_RECIPE = dict(
    parameters=_PARAMS,
    frame_tolerance=_FRAME,
    xy_tolerance_um=_XY,
    z_tolerance_um=_Z,
    exact_frame_threshold=_EXACT,
    xy_blend_start_um=_BLEND_START,
    xy_blend_width_um=_BLEND_WIDTH,
    weight_floor=_FLOOR,
    selection="nearest_scaled_then_cylindrical_gate",
)


@dataclass
class OffsetTargets:
    rows: np.ndarray
    delta: np.ndarray
    weights: np.ndarray


def offset_targets(children, features, truth, weight):
    """Use nearest annotations for supervision only. No identity survives an artificial ID split."""
    if not len(truth) or not len(children):
        return OffsetTargets(np.empty(0, dtype=int), np.empty((0, 4)), np.empty(0))
    # Subtract a common integer origin before any conversion of large frame IDs to float.
    origin = min(int(children.candidate_frame.min()), int(truth.frame.min()))
    end = max(int(children.candidate_frame.max()), int(truth.frame.max()))
    if end - origin > 2**50:
        raise ValueError("Frame range too large for triplet offset targets")
    proposed = np.column_stack(
        [children.candidate_frame.to_numpy(np.int64) - origin, children[GEOMETRY_COLUMNS].to_numpy(float)]
    )
    actual = np.column_stack(
        [truth.frame.to_numpy(np.int64) - origin, truth[GEOMETRY_COLUMNS].to_numpy(float)]
    )
    scale = np.array([_FRAME, _XY, _XY, _Z])
    nearest = cKDTree(actual / scale).query(proposed / scale)[1]
    delta = actual[nearest] - proposed
    dt, dx, dy, dz = delta.T
    rows = np.flatnonzero((abs(dt) <= _FRAME) & (np.hypot(dx, dy) <= _XY) & (abs(dz) <= _Z))
    weights = weight * (_FLOOR + np.sqrt(features.q_prior.to_numpy()[rows]))
    return OffsetTargets(rows, delta[rows], weights)


def fit_offsets(blocks):
    """Fit from the same omitted-scene features as the verifier, never its in-sample output."""
    parts = [(b.features, b.offsets) for b in blocks if len(b.offsets.rows)]
    if not parts:
        raise ValueError("No child observations near annotated events for offset training")
    x = pd.concat([features.iloc[t.rows] for features, t in parts], ignore_index=True)
    delta = np.concatenate([t.delta for _, t in parts])
    weights = np.concatenate([t.weights for _, t in parts])
    models = {}
    for key, target in zip(_KEYS, delta.T, strict=True):
        models[key] = HistGradientBoostingRegressor(**_PARAMS).fit(x, target, sample_weight=weights)
    exact = delta[:, 0] == 0
    # Small projects can have one class. Store the observed constant explicitly.
    models["exact"] = (
        bool(exact[0])
        if np.all(exact == exact[0])
        else HistGradientBoostingClassifier(**_PARAMS).fit(x, exact, sample_weight=weights)
    )
    return models


def save_offsets(directory, models):
    import skops.io as sio

    path = directory / "offsets.skops"
    sio.dump(models, path)
    return dict(recipe=OFFSET_RECIPE, weights_sha256=sha256(path))


def load_offsets(directory, metadata, columns):
    import skops.io as sio

    from .models import TRUSTED_SKLEARN_TYPES

    path = directory / "offsets.skops"
    if not isinstance(metadata, dict) or metadata.get("recipe") != OFFSET_RECIPE:
        raise ValueError("Incompatible triplet offset recipe")
    if sha256(path) != metadata.get("weights_sha256"):
        raise ValueError("Triplet offset checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError("Unsupported objects in triplet offsets")
    models = sio.load(path, trusted=sorted(unknown))
    if not isinstance(models, dict) or set(models) != {*_KEYS, "exact"}:
        raise ValueError("Missing triplet coordinate models")
    for key, model in models.items():
        if key == "exact" and type(model) is bool:
            continue
        expected = HistGradientBoostingClassifier if key == "exact" else HistGradientBoostingRegressor
        if (
            not isinstance(model, expected)
            or list(model.feature_names_in_) != list(columns)
            or any(model.get_params().get(k) != v for k, v in _PARAMS.items())
            or (key == "exact" and list(model.classes_) != [False, True])
        ):
            raise ValueError("Incompatible triplet offset model or feature order")
    return models


def _contact_velocity(features):
    """Estimate XY travel per frame, in µm, using only observed motions."""
    va, vb, vc = [
        features[[f"raw_{role}_velocity_x", f"raw_{role}_velocity_y"]].to_numpy(float) for role in "abc"
    ]
    child = np.isfinite(vc).all(axis=1)
    parents = ~child & np.isfinite(va).all(axis=1) & np.isfinite(vb).all(axis=1)
    step = ~(child | parents)
    velocity = vc.copy()
    if parents.any():
        diameters = features[["raw_small", "raw_large"]].to_numpy(float)[parents]
        if not np.isfinite(diameters).all() or (diameters <= 0).any():
            raise ValueError("Velocity blending requires positive finite parent diameters")
        volume = (diameters / diameters.max(axis=1, keepdims=True)) ** 3
        share = volume[:, :1] / volume.sum(axis=1, keepdims=True)
        velocity[parents] = vb[parents] + share * (va[parents] - vb[parents])
    if step.any():
        lag = features.raw_lag.to_numpy(float)[step]
        if not np.isfinite(lag).all() or (lag <= 0).any():
            raise ValueError("Velocity blending requires a positive parent-to-child lag")
        # Displacement from the two parents' measured volume center to the child.
        velocity[step] = features[["raw_step_x", "raw_step_y"]].to_numpy(float)[step] / lag[:, None]
    if not np.isfinite(velocity).all():
        raise ValueError("Nonfinite triplet displacement in velocity blending")
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    velocity *= (_XY / np.maximum(_XY, speed))[:, None]
    return velocity, dict(
        weight=_VELOCITY_WEIGHT,
        child=int(child.sum()),
        parents=int(parents.sum()),
        step=int(step.sum()),
        speed_limit_um_per_frame=_XY,
        capped=int((speed > _XY).sum()),
    )


def apply_offsets(events, features, models, last_frame, *, accelerator=None, blend_velocity=False):
    """Retain the observation frame for review and limit correction to the observed recording."""
    n = len(events)
    if len(features) != n:
        raise ValueError("Expected one feature row per retained triplet")
    delta = np.empty((n, 4))
    exact = np.empty(n)
    if n:
        classifier = models["exact"]
        joint = native_predictions(
            features,
            [models[key] for key in _KEYS],
            [] if type(classifier) is bool else [classifier],
            accelerator,
        )
        if joint is not None:
            # Copy into the usual writable row-major array for the geometry corrections below.
            delta[:] = joint[0]
            exact[:] = float(classifier) if type(classifier) is bool else joint[1][0]
        else:
            options = {"accelerator": accelerator} if accelerator is not None else {}
            for col, key in enumerate(_KEYS):
                delta[:, col] = models[key].predict(features, **options)
            exact[:] = (
                float(classifier)
                if type(classifier) is bool
                else classifier.predict_proba(features, **options)[:, 1]
            )
        if not np.isfinite(delta).all() or not np.isfinite(exact).all() or ((exact < 0) | (exact > 1)).any():
            raise ValueError("Invalid triplet offset estimates")

    observed = events.candidate_frame.to_numpy(np.int64)
    shift = np.rint(np.where(exact >= _EXACT, 0.0, np.clip(delta[:, 0], -_FRAME, _FRAME))).astype(np.int64)
    # Clip the displacement before adding it, including for high integer frame IDs.
    lower = events.parent_frame.to_numpy(np.int64) - observed + 1
    upper = int(last_frame) - observed
    if (lower > 0).any() or (upper < 0).any():
        raise ValueError("Invalid observation interval for triplet timing")
    limited = np.clip(shift, lower, upper)
    # Use the final bounded integer shift, including any exact-frame protection.
    xy = delta[:, 1:3]
    extra = {}
    if blend_velocity:
        velocity, extra["velocity_blend"] = _contact_velocity(features)
        xy += _VELOCITY_WEIGHT * (velocity * limited[:, None] - xy)
    # Near zero displacement preserve the robust XY estimate. A larger shift
    # uses the corrected displacement relative to the original child observation.
    measured = events[["child_" + key for key in GEOMETRY_COLUMNS]].to_numpy(float)
    distance = np.linalg.norm(xy, axis=1)
    xy *= (_XY / np.maximum(_XY, distance))[:, None]
    weight = np.clip((distance - _BLEND_START) / _BLEND_WIDTH, 0.0, 1.0)
    start = events[GEOMETRY_COLUMNS[:2]].to_numpy(float)
    position = start + weight[:, None] * (measured[:, :2] + xy - start)
    z = measured[:, 2] + np.clip(delta[:, 3], -_Z, _Z)
    result = events.drop(columns=["triplet_refined_z", "triplet_refined_xy"]).copy()
    result["child_frame"] = observed
    result["exact_frame_score"] = exact
    result["offset_xy_weight"] = weight
    result["candidate_frame"] = observed + limited
    result[GEOMETRY_COLUMNS] = np.column_stack([position, z])
    require_columns(result, GEOMETRY_COLUMNS, name="corrected triplets", finite=True)
    return result, dict(
        frame_updates=int(np.count_nonzero(limited)),
        clipped_frames=int(np.count_nonzero(shift != limited)),
        protected_frames=int((exact >= _EXACT).sum()),
        motion_xy_used=int((events.triplet_refined_xy.to_numpy() & (weight < 1)).sum()),
        **extra,
    )
