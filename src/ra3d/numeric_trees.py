"""Checked serialization and traversal shared by numeric RA3D inference models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import sklearn
from sklearn._loss.loss import HalfBinomialLoss
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

from .tree_acceleration import _pack

_BITS = np.zeros((0, 8), dtype=np.uint32)
_MIN_DEVICE_ROWS = 1024
_MISSING_BIN = 255
_BIN_BUFFER_BYTES = 8 * 1024 * 1024


def _matrix_data(matrix):
    data = matrix.to_numpy()
    return data if data.dtype in (np.float32, np.float64) else matrix.to_numpy(dtype=np.float64)


def native_predictions(matrix, regressors, classifiers, accelerator):
    """Predict several numeric outputs sharing the same checked feature order."""
    if accelerator is None or accelerator.device != "native" or matrix.shape[1] > accelerator.max_features:
        return None
    columns = tuple(matrix.columns)
    packed = []
    for model in (*regressors, *classifiers):
        if not isinstance(model, NumericForest) or model._packed is None:
            return None
        if columns != model.feature_names_in_:
            raise ValueError("Tree feature names or order differ from the fitted model")
        packed.append(model._packed)
    n = len(regressors)
    values = accelerator.score_group(packed, _matrix_data(matrix), regressors=n)
    scores = [HalfBinomialLoss().predict_proba(raw)[:, 1] for raw in values[n:]]
    return values[:n].T, scores


def _encode(tensors, prefix, model, *, iterations=None):
    if type(model) is bool:
        tensors[prefix + ".constant"] = np.array([model], dtype=bool)
        return
    if model.is_categorical_ is not None or model.n_trees_per_iteration_ != 1:
        raise ValueError("Tree export requires numeric, single-output boosted trees")
    count = model.max_iter if iterations is None else iterations
    shape = count, 2 * model.max_leaf_nodes - 1
    if not 1 <= shape[0] <= 1024 or not 1 <= shape[1] <= 64:
        raise ValueError("Unsupported numeric tree count or size")
    nodes = np.zeros(shape, dtype=PREDICTOR_RECORD_DTYPE)
    nodes["is_leaf"] = 1
    if len(model._predictors) != shape[0]:
        raise ValueError("Unexpected tree count")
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
        raise ValueError(f"Invalid numeric tree tensor {key}")
    return array


class NumericForest:
    """Traverse checked numeric trees with the same sklearn version used for fitting."""

    def __init__(self, tensors, prefix, columns, params):
        if (
            not isinstance(columns, list)
            or not 1 <= len(columns) <= 1024
            or not all(isinstance(name, str) for name in columns)
            or len(set(columns)) != len(columns)
        ):
            raise ValueError("Invalid numeric tree feature names")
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
            raise ValueError(f"Invalid numeric tree split or leaf in {prefix}")
        for child in (left, right):
            if (
                (child >= shape[1]).any()
                or (child[leaf] != 0).any()
                or ((child <= np.arange(shape[1])) & ~leaf).any()
            ):
                raise ValueError(f"Invalid numeric tree child index in {prefix}")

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
                    raise ValueError(f"Multiple parents in numeric tree {prefix}")
                depth[rows, indices] = depth[rows, j] + 1
        if ((depth[:, 1:] == 0) & ~leaf[:, 1:]).any():
            raise ValueError(f"Unreachable numeric tree split in {prefix}")
        self._predictors = [(TreePredictor(tree, _BITS, _BITS),) for tree in nodes]
        self._baseline_prediction = baseline.reshape(1, 1)

    @cached_property
    def _packed(self):
        return _pack(self, wide=True)

    @cached_property
    def _bins(self):
        """Index the exact split values on a private copy of the validated nodes."""
        nodes = np.stack([tree.nodes for (tree,) in self._predictors])
        inner = nodes["is_leaf"] == 0
        features = nodes["feature_idx"][inner]
        splits = nodes["num_threshold"][inner]
        indices = np.empty(len(splits), dtype=np.uint8)
        thresholds = []
        for column in range(self.n_features_in_):
            positions = features == column
            cuts, inverse = np.unique(splits[positions], return_inverse=True)
            # K distinct thresholds need K + 1 ordinary bins, plus one for NaN.
            if len(cuts) >= _MISSING_BIN:
                return None
            thresholds.append(cuts)
            indices[positions] = inverse
        nodes["bin_threshold"][inner] = indices
        return thresholds, [TreePredictor(tree, _BITS, _BITS) for tree in nodes]

    def _binned_scores(self, matrix, threads, raw):
        from sklearn.ensemble._hist_gradient_boosting.binning import _map_to_bins

        thresholds, trees = self._bins
        categorical = np.zeros(self.n_features_in_, dtype=np.uint8)
        block = _BIN_BUFFER_BYTES // self.n_features_in_
        for start in range(0, len(matrix), block):
            part = slice(start, start + block)
            values = matrix.iloc[part].to_numpy(dtype=np.float64)
            binned = np.empty(values.shape, dtype=np.uint8, order="F")
            # A nonmissing value maps to the first cut >= it. Comparing that
            # index with a split's index gives the original <= decision.
            _map_to_bins(values, thresholds, categorical, _MISSING_BIN, threads, binned)
            scores = raw[part]
            for tree in trees:
                scores += tree.predict_binned(binned, _MISSING_BIN, threads)
        return raw

    def _raw(self, matrix, accelerator, *, regression):
        if tuple(matrix.columns) != self.feature_names_in_:
            raise ValueError("Tree feature names or order differ from the fitted model")
        if (
            accelerator is not None
            and self.n_features_in_ <= accelerator.max_features
            and len(matrix) >= _MIN_DEVICE_ROWS
            and self._packed is not None
        ):
            return accelerator.score_packed(self._packed, _matrix_data(matrix), regression=regression)[:, 0]
        raw = np.full(len(matrix), self._baseline_prediction[0, 0])
        threads = _openmp_effective_n_threads()
        # The conversion cost pays off for large screening classifiers.
        # Small requests, wide motion features and regressors keep raw traversal.
        if (
            accelerator is None
            and not regression
            and len(matrix) >= 32768
            and self.n_features_in_ <= 128
            and len(self._predictors) >= 128
            and sklearn.__version__ == "1.7.1"
            and self._bins is not None
        ):
            return self._binned_scores(matrix, threads, raw)
        data = matrix.to_numpy(dtype=np.float64)
        feature_map = np.zeros(self.n_features_in_, dtype=np.uint32)
        for (tree,) in self._predictors:
            raw += tree.predict(data, _BITS, feature_map, threads)
        return raw

    def predict(self, matrix, *, accelerator=None):
        return self._raw(matrix, accelerator, regression=True)

    def decision_function(self, matrix, *, accelerator=None):
        """Return binary log odds before applying the logistic link."""
        return self._raw(matrix, accelerator, regression=False)

    def predict_proba(self, matrix, *, accelerator=None):
        return HalfBinomialLoss().predict_proba(self.decision_function(matrix, accelerator=accelerator))


@dataclass(frozen=True)
class DeviceForest:
    """Give each prediction its own device and audit without mutating cached weights."""

    forest: NumericForest
    accelerator: object

    def predict(self, matrix):
        return self.forest.predict(matrix, accelerator=self.accelerator)

    def predict_proba(self, matrix):
        return self.forest.predict_proba(matrix, accelerator=self.accelerator)


def predict_regressors(models, keys, matrix):
    """Share a single matrix when predicting several corrections of each event."""
    keys = tuple(keys)
    group = [models[key] for key in keys]
    if (
        group
        and len(matrix) >= _MIN_DEVICE_ROWS
        and all(isinstance(m, DeviceForest) and m.accelerator is group[0].accelerator for m in group)
    ):
        joint = native_predictions(matrix, [m.forest for m in group], [], group[0].accelerator)
        if joint is not None:
            return dict(zip(keys, joint[0].T, strict=True))
    elif all(isinstance(m, NumericForest) for m in group):
        # Consolidate mixed feature blocks once. Keep column checks in NumericForest.
        matrix = pd.DataFrame(
            matrix.to_numpy(dtype=np.float64), columns=matrix.columns, index=matrix.index, copy=False
        )
    return {key: model.predict(matrix) for key, model in zip(keys, group, strict=True)}
