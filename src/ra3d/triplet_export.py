"""Inference-only, numeric copies of fitted triplet detectors."""

from __future__ import annotations

from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save
from sklearn._loss.loss import HalfBinomialLoss
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

from .config import GEOMETRY_COLUMNS
from .io import write_json
from .tree_acceleration import _pack
from .triplet_offsets import OFFSET_RECIPE

_FORMAT = "ra3d.triplet-trees.v1"
_FILENAME = "trees.safetensors"
_BITS = np.zeros((0, 8), dtype=np.uint32)


def _encode(tensors, prefix, model):
    if type(model) is bool:
        tensors[prefix + ".constant"] = np.array([model], dtype=bool)
        return
    if model.is_categorical_ is not None or model.n_trees_per_iteration_ != 1:
        raise ValueError("Triplet export requires numeric, single-output boosted trees")
    shape = model.max_iter, 2 * model.max_leaf_nodes - 1
    nodes = np.zeros(shape, dtype=PREDICTOR_RECORD_DTYPE)
    nodes["is_leaf"] = 1
    if len(model._predictors) != shape[0]:
        raise ValueError("Unexpected triplet tree count")
    for i, (tree,) in enumerate(model._predictors):
        n = len(tree.nodes)
        if not 1 <= n <= shape[1] or tree.nodes["is_categorical"].any():
            raise ValueError("Invalid numeric tree")
        nodes[i, :n] = tree.nodes
    leaf = nodes["is_leaf"].astype(bool)
    tensors[prefix + ".baseline"] = model._baseline_prediction.ravel()
    tensors[prefix + ".value"] = np.where(leaf, nodes["value"], nodes["num_threshold"])
    tensors[prefix + ".feature"] = np.where(leaf, -1, nodes["feature_idx"]).astype(np.int16)
    for field in ("left", "right", "missing_go_to_left"):
        tensors[prefix + "." + field] = nodes[field].astype(np.uint8)


def _take(tensors, key, shape, dtype):
    array = tensors.pop(key, None)
    if array is None or array.shape != shape or array.dtype != dtype:
        raise ValueError(f"Invalid triplet tensor {key}")
    return array


class NumericForest:
    """Only raw split traversal uses sklearn internals, pinned to the training version."""

    def __init__(self, tensors, prefix, columns, params):
        if (
            not isinstance(columns, list)
            or not 1 <= len(columns) <= 1024
            or not all(isinstance(name, str) for name in columns)
            or len(set(columns)) != len(columns)
        ):
            raise ValueError("Invalid triplet feature names")
        self.feature_names_in_ = tuple(columns)
        self.n_features_in_ = len(columns)
        shape = params["max_iter"], 2 * params["max_leaf_nodes"] - 1
        baseline = _take(tensors, prefix + ".baseline", (1,), np.float64)
        value = _take(tensors, prefix + ".value", shape, np.float64)
        feature = _take(tensors, prefix + ".feature", shape, np.int16)
        left = _take(tensors, prefix + ".left", shape, np.uint8)
        right = _take(tensors, prefix + ".right", shape, np.uint8)
        missing = _take(tensors, prefix + ".missing_go_to_left", shape, np.uint8)

        # No unchecked feature or child index can reach a compiled tree walker.
        # Requiring forward edges rules out cycles even in disconnected padding.
        leaf = feature == -1
        if (
            not np.isfinite(baseline).all()
            or not np.isfinite(value[leaf]).all()
            or np.isnan(value).any()
            or np.isneginf(value).any()
            or (feature < -1).any()
            or (feature >= len(columns)).any()
            or (missing > 1).any()
            or ((left == right) & ~leaf).any()
        ):
            raise ValueError(f"Invalid triplet split or leaf in {prefix}")
        for child in (left, right):
            if (
                (child >= shape[1]).any()
                or (child[leaf] != 0).any()
                or ((child <= np.arange(shape[1])) & ~leaf).any()
            ):
                raise ValueError(f"Invalid triplet child index in {prefix}")

        nodes = np.zeros(shape, dtype=PREDICTOR_RECORD_DTYPE)
        nodes["is_leaf"] = leaf
        nodes["feature_idx"] = np.maximum(0, feature)
        nodes["num_threshold"] = np.where(leaf, 0.0, value)
        nodes["value"] = np.where(leaf, value, 0.0)
        nodes["missing_go_to_left"] = missing
        nodes["left"], nodes["right"] = left, right
        depth = nodes["depth"]
        for j in range(shape[1] - 1):
            rows = np.flatnonzero(~leaf[:, j])
            for child in (left, right):
                indices = child[rows, j]
                if depth[rows, indices].any():
                    raise ValueError(f"Multiple parents in triplet tree {prefix}")
                depth[rows, indices] = depth[rows, j] + 1
        if ((depth[:, 1:] == 0) & ~leaf[:, 1:]).any():
            raise ValueError(f"Unreachable triplet split in {prefix}")
        self._predictors = [(TreePredictor(tree, _BITS, _BITS),) for tree in nodes]
        self._baseline_prediction = baseline.reshape(1, 1)

    @cached_property
    def _packed(self):
        return _pack(self, wide=True)

    def _raw(self, matrix, accelerator, *, regression):
        if tuple(matrix.columns) != self.feature_names_in_:
            raise ValueError("Triplet tree feature names or order differ from the fitted model")
        if (
            accelerator is not None
            and self.n_features_in_ <= accelerator.max_features
            and len(matrix) >= 1024
            and self._packed is not None
        ):
            data = matrix.to_numpy()
            if data.dtype not in (np.float32, np.float64):
                data = matrix.to_numpy(dtype=np.float64)
            return accelerator.score_packed(self._packed, data, regression=regression)[:, 0]
        data = matrix.to_numpy(dtype=np.float64)
        raw = np.full(len(data), self._baseline_prediction[0, 0])
        threads = _openmp_effective_n_threads()
        feature_map = np.zeros(self.n_features_in_, dtype=np.uint32)
        for (tree,) in self._predictors:
            raw += tree.predict(data, _BITS, feature_map, threads)
        return raw

    def predict(self, matrix, *, accelerator=None):
        return self._raw(matrix, accelerator, regression=True)

    def predict_proba(self, matrix, *, accelerator=None):
        return HalfBinomialLoss().predict_proba(self._raw(matrix, accelerator, regression=False))


def _decode(payload, config):
    try:
        tensors = load(payload)
    except SafetensorError as exc:
        raise ValueError("Invalid numeric triplet payload") from exc
    classifier = NumericForest(tensors, "triplets", config.get("features"), config["parameters"])
    verifier = offsets = identity = None
    if "motion" in config:
        motion = config["motion"]
        columns = motion.get("features")
        verifier = NumericForest(tensors, "motion", columns, motion["recipe"]["parameters"])
        if "identity" in config:
            identity = NumericForest(tensors, "identity", columns, config["identity"]["recipe"]["parameters"])
        if "offsets" in config:
            metadata = config["offsets"]
            if not isinstance(metadata, dict) or metadata.get("recipe") != OFFSET_RECIPE:
                raise ValueError("Incompatible triplet offset recipe")
            offsets = {}
            for key in ("candidate_frame", *GEOMETRY_COLUMNS, "exact"):
                if key == "exact" and "exact.constant" in tensors:
                    offsets[key] = bool(_take(tensors, "exact.constant", (1,), np.bool_)[0])
                else:
                    offsets[key] = NumericForest(tensors, key, columns, OFFSET_RECIPE["parameters"])
    if tensors:
        raise ValueError("Unexpected triplet tensors")
    return classifier, verifier, offsets, identity


def load_export(directory, config, model_sha256):
    names = ("triplets.skops", "motion.skops", "offsets.skops", "identity.skops")
    if any((directory / name).exists() for name in names):
        raise ValueError("Keep fitted and exported triplet models in separate directories")
    manifest = json.loads((directory / "deployment.json").read_text())
    payload = (directory / _FILENAME).read_bytes()
    if manifest != dict(
        format=_FORMAT, model_sha256=model_sha256, weights_sha256=sha256(payload).hexdigest()
    ):
        raise ValueError("Invalid triplet deployment format or checksum")
    return _decode(payload, config), manifest


def export_triplets(model, output):
    """Export one verified fit, without the training estimators, recordings or validation folds."""
    from .triplet_model import TripletDetector

    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty output directory for export")
    detector = TripletDetector(model)
    if detector.deployment is not None:
        raise ValueError("Export from the original fitted triplet model")
    tensors = {}
    _encode(tensors, "triplets", detector.classifier)
    if detector.verifier is not None:
        _encode(tensors, "motion", detector.verifier)
    if detector.identity is not None:
        _encode(tensors, "identity", detector.identity)
    for key, estimator in (detector.offsets or {}).items():
        _encode(tensors, key, estimator)
    payload = save(tensors)
    _decode(payload, detector.config)
    source = (Path(model) / "triplets.json").read_bytes()
    if sha256(source).hexdigest() != detector.model_sha256:
        raise ValueError("Triplet configuration changed during export")
    manifest = dict(
        format=_FORMAT, model_sha256=detector.model_sha256, weights_sha256=sha256(payload).hexdigest()
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "triplets.json").write_bytes(source)
    (output / _FILENAME).write_bytes(payload)
    write_json(manifest, output / "deployment.json")
    return dict(**manifest, output=str(output), bytes=len(payload))
