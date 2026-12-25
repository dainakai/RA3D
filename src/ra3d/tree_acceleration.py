"""Opt-in native CPU and CUDA execution for compatible numeric gradient-boosted classifiers."""

from __future__ import annotations

import re

import numpy as np


def _pack(model):
    """Use 20 bits for both children, the feature index and the missing-value branch.

    A leaf points to itself for the remaining steps of the tree walk.
    """
    trees = len(model._predictors)
    if not (1 <= trees <= 1024 and 1 <= model.n_features_in_ <= 128):
        return None
    params = np.zeros((trees, 64), dtype=np.int32)
    thresholds = np.zeros((trees, 64), dtype=np.float64)
    values = np.zeros((trees, 64), dtype=np.float64)
    depths = np.zeros(trees, dtype=np.int32)
    for t, (tree,) in enumerate(model._predictors):
        nodes = tree.nodes
        n = len(nodes)
        # Child indices use six bits each. Validate every encoded field before
        # converting it into a memory offset, including unused leaf fields.
        if not 1 <= n <= 64 or nodes["depth"].max() >= n:
            return None
        leaf = nodes["is_leaf"].astype(bool)
        left = np.where(leaf, np.arange(n), nodes["left"])
        right = np.where(leaf, np.arange(n), nodes["right"])
        feature = np.where(leaf, 0, nodes["feature_idx"])
        if (
            np.any((left < 0) | (left >= n) | (right < 0) | (right >= n))
            or np.any((feature < 0) | (feature >= model.n_features_in_))
            or np.any(nodes["is_categorical"])
            or np.any(nodes["missing_go_to_left"] > 1)
        ):
            return None
        params[t, :n] = (
            left | (right << 6) | (feature << 12) | (nodes["missing_go_to_left"].astype(np.int32) << 19)
        )
        thresholds[t, :n] = nodes["num_threshold"]
        values[t, :n] = nodes["value"]
        depths[t] = nodes["depth"].max()
    return params, thresholds, values, depths, np.asarray(model._baseline_prediction, dtype=np.float64)


def tree_accelerator(device):
    """Leave CPU installations independent of the optional Triton runtime."""
    if str(device) == "cpu":
        return None
    if str(device) == "native":
        try:
            from .native_cpu import score
        except ImportError as exc:
            raise RuntimeError(
                "Native CPU acceleration requires the optional extension. "
                "Run RA3D_BUILD_NATIVE=1 python -m pip install -e . from the source tree "
                "or use --tree-device cpu."
            ) from exc
        return _TreeAccelerator("native", score)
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
    """One inference run's device choice and list of classifiers actually accelerated."""

    def __init__(self, device, score):
        self.device = device
        self._score = score
        self.calls = []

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

    def score_packed(self, packed, data):
        """Score a validated numeric matrix against a checked packed classifier."""
        raw = self._score(packed, data, self.device)
        self.calls.append({"rows": len(data), "features": data.shape[1], "trees": len(packed[0])})
        return raw

    def audit(self):
        return {"device": self.device, "classifiers": list(self.calls)}
