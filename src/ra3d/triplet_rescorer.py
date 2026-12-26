"""Recheck plausible parent/child proposals with an additional noise-trained classifier."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save
from scipy.special import expit
from threadpoolctl import threadpool_limits

from ._core.windows import TrackIndex
from .event_projection import DepthCalibration
from .io import read_table, sha256, write_json
from .numeric_trees import NumericForest, _encode
from .tracks import read_tracks
from .triplet_motion import EVIDENCE_FLOOR
from .triplets import _indexed_features

_FORMAT = "ra3d.triplet-rescorer.v1"
_FILENAME = "weights.safetensors"


def _manifest(detector, checksum):
    """Pair the supplement with one fitted model, including its exact training inputs."""
    config = detector.config
    if config["schema"] != "ra3d.triplets.v6":
        raise ValueError("The proposal rescorer requires a v6 triplet model trained with --verify-delays")
    augmentation = config["motion"]["recipe"]["augmentation"]
    return dict(
        format=_FORMAT,
        model_sha256=detector.model_sha256,
        weights_sha256=checksum,
        training_scenes=config["training_scenes"],
        recipe=dict(
            seed=augmentation["seed"],
            perturbations=augmentation["perturbations"],
            weights=augmentation["weights"],
            label=config["label"],
            parameters=config["parameters"],
            evidence_floor=EVIDENCE_FLOOR,
            combination="mean_log_odds_before_child_selection",
        ),
    )


def _decode(payload, config):
    try:
        tensors = load(payload)
    except SafetensorError as exc:
        raise ValueError("Invalid numeric triplet rescorer") from exc
    model = NumericForest(tensors, "primary", config["features"], config["parameters"])
    if tensors:
        raise ValueError("Unexpected triplet rescorer tensors")
    return model


@dataclass(frozen=True)
class TripletRescorer:
    """A checked numeric classifier. Per-recording counts stay local to each prediction."""

    model: NumericForest
    manifest: dict

    @classmethod
    def read(cls, directory, detector):
        directory = Path(directory)
        manifest = json.loads((directory / "rescorer.json").read_bytes())
        payload = (directory / _FILENAME).read_bytes()
        if manifest != _manifest(detector, hashlib.sha256(payload).hexdigest()):
            raise ValueError("Triplet rescorer model, recipe or weights checksum mismatch")
        return cls(_decode(payload, detector.config), manifest)

    def score(self, primary, features, *, accelerator=None):
        """Average logits only above the original evidence floor, before grouping children."""
        if not len(features):
            return np.empty(0), 0
        if isinstance(primary, NumericForest):
            logits = primary.decision_function(features, accelerator=accelerator)
        else:
            raw = (
                accelerator.predict(primary, features)
                if accelerator is not None and len(features) >= 1024
                else None
            )
            logits = primary.decision_function(features) if raw is None else raw[:, 0]
        # Native logits can be read-only. Never invert probabilities near 0 or 1.
        scores = expit(logits)
        rows = np.flatnonzero(scores >= EVIDENCE_FLOOR)
        if len(rows):
            extra = self.model.decision_function(features.iloc[rows], accelerator=accelerator)
            scores[rows] = expit(0.5 * (logits[rows] + extra))
        return scores, len(rows)


def _samples(detector, project, workers, progress):
    from .triplet_model import _check_scene, _training_files, _training_views, triplet_targets

    config = detector.config
    scenes = config["training_scenes"]
    calibration = DepthCalibration(**config["training_calibration"])
    training = _training_files(project, calibration, selected=set(scenes))
    if not scenes or list(training) != scenes:
        raise ValueError("Project is missing a training recording from the triplet model")
    for scene, (paths, units) in training.items():
        record = config["scenes"][str(scene)]
        if vars(units) != record["units"] or {k: sha256(p) for k, p in paths.items()} != record["sha256"]:
            raise ValueError(f"Scene {scene} inputs or units differ from the triplet fit")
        raw, truth, mapping = (
            read_tracks(paths["raw"]),
            read_table(paths["truth"]),
            read_table(paths["mapping"]),
        )
        for table in (raw, truth, mapping):
            _check_scene(table, scene)
        clean = _indexed_features(TrackIndex(raw), calibration, units, workers=workers)
        views = _training_views(scene, raw, clean, calibration, units, True, workers, mapping)
        for case, _, events, features, view_mapping in views:
            if list(features) != config["features"]:
                raise ValueError("Rescorer inputs differ from the triplet feature order")
            labels = triplet_targets(events, features, truth, view_mapping)
            if case == "clean" and (len(labels) != record["triplets"] or labels.sum() != record["positives"]):
                raise ValueError(f"Scene {scene} candidate labels differ from the triplet fit")
            if progress:
                progress(
                    dict(
                        stage="rescorer",
                        scene=scene,
                        case=case,
                        rows=len(labels),
                        positives=int(labels.sum()),
                    )
                )
            yield (case, scene), (features, labels)


def _fit_supplement(detector, views, output):
    from .triplet_model import _fit_arrays

    manifest = _manifest(detector, None)
    recipe = manifest["recipe"]
    # Select only the recordings used by this fold. Preserve view and scene
    # order for deterministic histogram binning and tie handling.
    keys = [
        (case, s) for case in recipe["weights"] for s in manifest["training_scenes"] if (case, s) in views
    ]
    matrices, labels = zip(*(views[key] for key in keys), strict=True)
    weights = np.concatenate([np.full(len(views[key][1]), recipe["weights"][key[0]]) for key in keys])
    fitted = _fit_arrays(matrices, labels, recipe["parameters"], weights)
    tensors = {}
    _encode(tensors, "primary", fitted)
    payload = save(tensors)
    _decode(payload, detector.config)
    manifest["weights_sha256"] = hashlib.sha256(payload).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with (output / _FILENAME).open("xb") as stream:
        stream.write(payload)
    write_json(manifest, output / "rescorer.json")
    return dict(
        **manifest, rows=len(weights), positives=sum(int(y.sum()) for y in labels), output=str(output)
    )


def train_triplet_rescorer(model, project, output, *, cpu_threads=4, save_fold_models=False, progress=None):
    """Fit a small supplement without refitting any component of the original detector."""
    from .triplet_model import TripletDetector

    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty directory for the triplet rescorer")
    detector = TripletDetector(model)
    scenes = _manifest(detector, None)["training_scenes"]
    folds = {}
    if save_fold_models:
        for scene in scenes:
            folds[scene] = TripletDetector.from_fold(model, scene, detector.config)
    with threadpool_limits(limits=cpu_threads):
        views = dict(_samples(detector, project, cpu_threads, progress))
        result = _fit_supplement(detector, views, output)
        for scene, fold in folds.items():
            fitted = _fit_supplement(fold, views, output / "folds" / f"scene{scene}")
            if progress:
                progress(
                    dict(stage="omitted", scene=scene, rows=fitted["rows"], positives=fitted["positives"])
                )
    return result
