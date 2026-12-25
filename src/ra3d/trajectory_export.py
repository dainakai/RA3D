"""Write a numeric inference copy of a trajectory detector and check each fitted stage."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from safetensors import SafetensorError
from safetensors.numpy import load, save
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ._core.residual import TARGETS
from .config import STAGE1_FEATURES, STATIC_FEATURES
from .contact_timing import TIMING_FEATURES
from .event_context import CONTEXT_RECIPE
from .io import write_json
from .numeric_trees import NumericForest, _encode
from .refinement import COORDINATES

_FORMAT = "ra3d.trajectory-trees.v1"
_FILENAME = "trees.safetensors"


def _columns(config):
    yield "screen", STAGE1_FEATURES
    yield "static", STATIC_FEATURES
    yield "ranker", config["features"]
    for key in TARGETS:
        yield "offsets." + key, STATIC_FEATURES
    if "refinement" in config:
        motion = config["features"][: CONTEXT_RECIPE["refinement_inputs"]]
        if "contact_timing" in config:
            motion = motion + TIMING_FEATURES
        for key in COORDINATES:
            yield "refinement." + key, motion


def _decode(payload, config):
    try:
        tensors = load(payload)
    except SafetensorError as exc:
        raise ValueError("Invalid numeric trajectory payload") from exc
    models = {}
    for prefix, columns in _columns(config):
        feature = tensors.get(prefix + ".feature")
        if feature is None or feature.ndim != 2:
            raise ValueError(f"Missing or invalid trajectory tree dimensions for {prefix}")
        trees, nodes = feature.shape
        # Some early fits have fewer rounds than the training limit.
        if not (1 <= trees <= 1024 and 3 <= nodes <= 63 and nodes % 2):
            raise ValueError(f"Invalid trajectory tree dimensions for {prefix}")
        params = dict(max_iter=trees, max_leaf_nodes=(nodes + 1) // 2)
        if prefix in ("screen", "static") and "screening_parameters" in config:
            expected = config["screening_parameters"]
            if trees > expected["max_iter"] or params["max_leaf_nodes"] != expected["max_leaf_nodes"]:
                raise ValueError("Trajectory screening dimensions do not match the configured recipe")
        model = NumericForest(tensors, prefix, columns, params)
        group, _, key = prefix.partition(".")
        if key:
            models.setdefault(group, {})[key] = model
        else:
            models[group] = model
    if tensors:
        raise ValueError("Unexpected trajectory tensors")
    return models


def load_export(directory, config, model_sha256):
    if (directory / "trajectory.skops").exists():
        raise ValueError("Keep fitted and exported trajectory models in separate directories")
    manifest = json.loads((directory / "deployment.json").read_text())
    payload = (directory / _FILENAME).read_bytes()
    if manifest != dict(
        format=_FORMAT, model_sha256=model_sha256, weights_sha256=sha256(payload).hexdigest()
    ):
        raise ValueError("Invalid trajectory deployment format or checksum")
    return _decode(payload, config), manifest


def export_track_model(model, output):
    """Retain the original model ID, feature order and each fitted tree in inference order."""
    from .track_model import TrackDetector

    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty output directory for export")
    detector = TrackDetector(model)
    if detector.deployment is not None:
        raise ValueError("Export from the original fitted trajectory model")
    tensors = {}
    for prefix, _ in _columns(detector.config):
        group, _, key = prefix.partition(".")
        estimator = detector.models[group]
        if key:
            estimator = estimator[key]
            valid = type(estimator) is HistGradientBoostingRegressor and estimator.loss == "squared_error"
        else:
            valid = (
                type(estimator) is HistGradientBoostingClassifier
                and estimator.loss == "log_loss"
                # A small project can have a single label after grouping proposals.
                # Keep its fitted binary score, including the original intercept.
                and list(estimator.classes_) in ([0], [1], [0, 1])
            )
        if not valid:
            raise ValueError(f"Unsupported trajectory estimator or loss for {prefix}")
        _encode(tensors, prefix, estimator, iterations=estimator.n_iter_)
    payload = save(tensors)
    _decode(payload, detector.config)
    source = (Path(model) / "trajectory.json").read_bytes()
    if sha256(source).hexdigest() != detector.model_sha256:
        raise ValueError("Trajectory configuration changed during export")
    manifest = dict(
        format=_FORMAT, model_sha256=detector.model_sha256, weights_sha256=sha256(payload).hexdigest()
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "trajectory.json").write_bytes(source)
    (output / _FILENAME).write_bytes(payload)
    write_json(manifest, output / "deployment.json")
    return dict(**manifest, output=str(output), bytes=len(payload))


@dataclass(frozen=True)
class _RunForest:
    """Give each prediction its own device and audit without mutating cached weights."""

    forest: NumericForest
    accelerator: object

    def predict(self, matrix):
        return self.forest.predict(matrix, accelerator=self.accelerator)

    def predict_proba(self, matrix):
        return self.forest.predict_proba(matrix, accelerator=self.accelerator)


def for_device(models, accelerator):
    """Use the same correction and ranking functions as the fitted pipeline."""
    if accelerator is None or not isinstance(models["screen"], NumericForest):
        return models
    result = models.copy()
    for key in ("screen", "static"):
        result[key] = _RunForest(models[key], accelerator)
    if accelerator.device == "native":
        result["ranker"] = _RunForest(models["ranker"], accelerator)
        for group in ("offsets", "refinement"):
            if group in models:
                result[group] = {k: _RunForest(v, accelerator) for k, v in models[group].items()}
    return result
