"""Fit a separate first-child frame classifier using only out-of-recording proposals."""

from __future__ import annotations

from collections import defaultdict
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from safetensors.numpy import save
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .config import GEOMETRY_COLUMNS
from .event_projection import DepthCalibration
from .io import write_json
from .numeric_trees import _encode
from .triplet_model import (
    TripletDetector,
    _fit,
    _fit_arrays,
    _motion_inputs,
    _supplement_inputs,
    _training_views,
)
from .triplet_onset import (
    ONSET_FILE,
    ONSET_LABEL,
    ONSET_PARAMS,
    RADIUS,
    decode_onset,
    onset_features,
    onset_manifest,
)


def _targets(children, truth):
    """Choose one nearby annotation for supervision in calibrated coordinates."""
    cfg = ONSET_LABEL
    origin = min(int(children.candidate_frame.min()), int(truth.frame.min()))
    end = max(int(children.candidate_frame.max()), int(truth.frame.max()))
    if end - origin > 2**50:
        raise ValueError("Frame range too large for onset targets")
    observed = np.column_stack(
        [children.candidate_frame.to_numpy(np.int64) - origin, children[GEOMETRY_COLUMNS].to_numpy(float)]
    )
    actual = np.column_stack(
        [truth.frame.to_numpy(np.int64) - origin, truth[GEOMETRY_COLUMNS].to_numpy(float)]
    )
    scales = [cfg["time_scale_frames"], cfg["xy_limit_um"], cfg["xy_limit_um"], cfg["depth_scale_um"]]
    nearest = cKDTree(actual / scales).query(observed / scales)[1]
    delta = actual[nearest] - observed
    dt, dx, dy, dz = delta.T
    lag = children.candidate_frame.to_numpy(np.int64) - children.parent_frame.to_numpy(np.int64)
    rows = np.flatnonzero(
        (abs(dt) <= RADIUS)
        & (lag + dt > 0)
        & (np.hypot(dx, dy) <= cfg["xy_limit_um"])
        & (abs(dz) <= cfg["depth_limit_um"])
    )
    return rows, delta[rows]


def _training_rows(index, children, motion, truth, units, weight):
    """Keep all possible times of a child only when its path agrees with truth at contact."""
    if children.empty or truth.empty:
        return
    rows, delta = _targets(children, truth)
    last = int(index.frames.max())
    for start in range(0, len(rows), 4096):
        indices = rows[start : start + 4096]
        target = delta[start : start + 4096]
        p = children.iloc[indices]
        x = motion.iloc[indices]
        features, owner, shift, location = onset_features(index, p, x, units, last)
        exact = shift == target[owner, 0]
        source = owner[exact]
        actual = p[["x_um", "y_um"]].to_numpy(float) + target[:, 1:3]
        error = np.linalg.norm(actual[source] - location[exact], axis=1)
        keep = np.zeros(len(p), bool)
        keep[source] = error <= ONSET_LABEL["path_limit_um"]
        take = keep[owner]
        if take.any():
            weights = weight * (ONSET_LABEL["weight_floor"] + np.sqrt(x.q_prior.to_numpy()))
            yield features.loc[take], exact[take], weights[owner[take]]


def _classifiers(parts, folds, progress):
    """A primary classifier never sees its own source recording or the outer holdout."""
    models = {}
    for size in (1, 2) if folds else (1,):
        for omit in combinations(parts, size):
            if len(omit) == 1 and folds:
                # The checked outer fold already contains this exact first-stage fit.
                primary = folds[omit[0]].classifier
            else:
                primary = _fit([part for key, part in parts.items() if key not in omit])
            models[omit] = primary
            if progress:
                progress(dict(stage="onset_primary", omitted=omit))
    return models


def _samples(detector, project, workers, folds, progress):
    calibration = DepthCalibration(**detector.config["training_calibration"])
    recipe = detector.config["motion"]["recipe"]["augmentation"]
    recordings = {}
    parts = {}
    for scene, units, raw, truth, mapping, part in _supplement_inputs(detector, project, workers):
        recordings[scene] = (units, raw, truth)
        parts[scene] = part
    classifiers = _classifiers(parts, folds, progress)
    samples = defaultdict(list)
    for scene, (units, raw, truth) in recordings.items():
        # Observation identities are needed for the primary fit only. The onset
        # labels depend on physical positions even when a track has fragmented.
        views = _training_views(scene, raw, parts.pop(scene), calibration, units, True, workers, None)
        for case, index, events, features, _ in views:
            for omit, initial in classifiers.items():
                if scene not in omit:
                    continue
                children, motion, _ = _motion_inputs(
                    initial, events, features, index, calibration, units, workers=workers
                )
                outer = next((s for s in omit if s != scene), None)
                samples[outer].extend(
                    _training_rows(index, children, motion, truth, units, recipe["weights"][case])
                )
            if progress:
                progress(dict(stage="onset_view", scene=scene, case=case, triplets=len(events)))
    return samples


def _fit_model(detector, samples, output):
    if not samples:
        raise ValueError("No training children near contact for the onset model")
    matrices, labels, weights = zip(*samples, strict=True)
    fitted = _fit_arrays(matrices, labels, ONSET_PARAMS, np.concatenate(weights))
    tensors = {}
    _encode(tensors, "step", fitted)
    payload = save(tensors)
    decode_onset(payload)
    manifest = onset_manifest(detector, hashlib.sha256(payload).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    with (output / ONSET_FILE).open("xb") as stream:
        stream.write(payload)
    write_json(manifest, output / "onset.json")
    return dict(
        output=str(output),
        rows=sum(map(len, labels)),
        positives=sum(int(y.sum()) for y in labels),
        **manifest,
    )


def train_triplet_onset(model, project, output, *, cpu_threads=4, save_fold_models=False, progress=None):
    """Fit the optional onset component with the checked inputs of a v6 model."""
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty directory for the onset model")
    detector = TripletDetector(model)
    scenes = onset_manifest(detector, None)["training_scenes"]
    folds = {}
    if save_fold_models:
        for scene in scenes:
            folds[scene] = TripletDetector.from_fold(model, scene, detector.config)
    with threadpool_limits(limits=cpu_threads):
        samples = _samples(detector, project, cpu_threads, folds, progress)
        result = _fit_model(detector, samples.pop(None, []), output)
        if progress:
            progress(
                dict(stage="onset_fit", omitted=None, rows=result["rows"], positives=result["positives"])
            )
        for scene, fold in folds.items():
            fit = _fit_model(fold, samples.pop(scene, []), output / "folds" / f"scene{scene}")
            if progress:
                progress(dict(stage="onset_fit", omitted=scene, rows=fit["rows"], positives=fit["positives"]))
    return result
