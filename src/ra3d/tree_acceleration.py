"""Opt-in native CPU and CUDA execution for compatible numeric gradient-boosted trees."""

from __future__ import annotations

import re

import numpy as np


def _pack(model, *, wide=False):
    """Keep the missing branch at bit 19 and store extra CPU feature bits at 20–22.

    A leaf points to itself for the remaining steps of the tree walk.
    """
    trees = len(model._predictors)
    if not (1 <= trees <= 1024 and 1 <= model.n_features_in_ <= (1024 if wide else 128)):
        return None
    # Stack the small trees once, then check and encode the entire forest.
    # An edge into a shorter tree's padding must fail even if it fits in six bits.
    parts = [tree.nodes for (tree,) in model._predictors]
    sizes = np.array([len(part) for part in parts])
    if sizes.min() < 1 or sizes.max() > 64:
        return None
    nodes = np.zeros((trees, 64), dtype=parts[0].dtype)
    for row, part in zip(nodes, parts, strict=True):
        if part.dtype != nodes.dtype or part.ndim != 1:
            return None
        row[: len(part)] = part
    leaf = nodes["is_leaf"].astype(bool)
    index = np.arange(64)
    left = np.where(leaf, index, nodes["left"])
    right = np.where(leaf, index, nodes["right"])
    feature = np.where(leaf, 0, nodes["feature_idx"])
    depths = nodes["depth"].max(axis=1)
    if (
        (depths >= sizes).any()
        or (left < 0).any()
        or (left >= sizes[:, None]).any()
        or (right < 0).any()
        or (right >= sizes[:, None]).any()
        or (feature < 0).any()
        or (feature >= model.n_features_in_).any()
        or nodes["is_categorical"].any()
        or (nodes["missing_go_to_left"] > 1).any()
    ):
        return None
    params = (
        left
        | (right << 6)
        | ((feature & 127) << 12)
        | ((feature >> 7) << 20)
        | (nodes["missing_go_to_left"].astype(np.int32) << 19)
    ).astype(np.int32)
    thresholds = np.ascontiguousarray(nodes["num_threshold"], dtype=np.float64)
    values = np.ascontiguousarray(nodes["value"], dtype=np.float64)
    depths = depths.astype(np.int32)
    return params, thresholds, values, depths, np.asarray(model._baseline_prediction, dtype=np.float64)


def tree_accelerator(device):
    """Leave CPU installations independent of the optional Triton runtime."""
    if str(device) == "cpu":
        return None
    if str(device) == "native":
        try:
            from .native_cpu import MAX_FEATURES, score
        except ImportError as exc:
            raise RuntimeError(
                "Native CPU acceleration requires the optional extension. "
                "Run RA3D_BUILD_NATIVE=1 python -m pip install -e . from the source tree "
                "or use --tree-device cpu."
            ) from exc
        return _TreeAccelerator("native", score, max_features=MAX_FEATURES)
    if not re.fullmatch(r"cuda(?::[0-9]+)?", str(device)):
        raise ValueError("Choose cpu, native or cuda:N for the tree device")
    import torch

    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA tree scoring requires an NVIDIA GPU and PyTorch with CUDA")
    index = int(str(device).split(":")[1]) if ":" in str(device) else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise ValueError(f"Unavailable tree device cuda:{index}")
    try:
        from ._cuda_trees import score
    except ImportError as exc:
        raise RuntimeError(
            "CUDA tree scoring requires a compatible Triton installation. Use --tree-device cpu to disable it."
        ) from exc
    return _TreeAccelerator(f"cuda:{index}", score)


class _TreeAccelerator:
    """One inference run's device choice and list of ensembles actually accelerated."""

    def __init__(self, device, score, *, max_features=128):
        self.device = device
        self.max_features = max_features
        self._score = score
        self.calls = []
        self.regressors = []

    def predict(self, model, matrix):
        from sklearn.utils.validation import validate_data

        packed = _pack(model)
        if packed is None:
            return None
        # Same names, column-count and missing-data checks as _preprocess_X.
        # Keep native float32 tables in that format until the kernel promotes
        # each observation to float64 for comparison with the fitted split.
        data = validate_data(
            model, matrix, reset=False, dtype=[np.float64, np.float32], ensure_all_finite=False
        )
        return self.score_packed(packed, data)

    def score_packed(self, packed, data, *, regression=False):
        """Score a validated numeric matrix against a checked packed ensemble."""
        if data.shape[1] > self.max_features:
            raise ValueError("Too many features for this tree device")
        raw = self._score(packed, data, self.device)
        self._record(packed, data, regression)
        return raw

    def _record(self, packed, data, regression):
        calls = self.regressors if regression else self.calls
        calls.append({"rows": len(data), "features": data.shape[1], "trees": len(packed[0])})

    def score_group(self, forests, data, *, regressors):
        """Score compatible packed CPU forests and account for each output separately."""
        if self.device != "native" or data.shape[1] > self.max_features:
            raise ValueError("This tree device cannot score the requested group")
        from .native_cpu import score_group

        raw = score_group(forests, data)
        for i, packed in enumerate(forests):
            self._record(packed, data, i < regressors)
        return raw

    def audit(self):
        audit = {"device": self.device, "classifiers": list(self.calls)}
        if self.regressors:
            audit["regressors"] = list(self.regressors)
        return audit
