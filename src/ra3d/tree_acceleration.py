"""Opt-in CUDA execution for compatible numeric gradient-boosted classifiers."""

from __future__ import annotations

import re

import numpy as np


def _pack(model):
    """Pack each split into 28 bits. Leaf rows point to themselves after arrival."""
    trees = len(model._predictors)
    if not (1 <= trees <= 1024 and 1 <= model.n_features_in_ <= 128):
        return None
    params = np.zeros((trees, 64), dtype=np.int32)
    values = np.zeros((trees, 64), dtype=np.float64)
    depths = np.zeros(trees, dtype=np.int32)
    for t, (tree,) in enumerate(model._predictors):
        nodes = tree.nodes
        n = len(nodes)
        # Child indices use six bits each. Validate every encoded field before
        # converting it into a GPU memory offset, including unused leaf fields.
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
            left
            | (right << 6)
            | (feature << 12)
            | (nodes["bin_threshold"].astype(np.int32) << 19)
            | (nodes["missing_go_to_left"].astype(np.int32) << 27)
        )
        values[t, :n] = nodes["value"]
        depths[t] = nodes["depth"].max()
    return params, values, depths, np.asarray(model._baseline_prediction, dtype=np.float64)


def tree_accelerator(device):
    """Leave CPU installations independent of the optional Triton runtime."""
    if str(device) == "cpu":
        return None
    if not re.fullmatch(r"cuda(?::[0-9]+)?", str(device)):
        raise ValueError("Choose cpu or cuda:N for the tree device")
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

    def predict(self, model, bins):
        packed = _pack(model)
        if packed is None:
            return None
        if bins.ndim != 2 or bins.shape[1] != model.n_features_in_ or bins.dtype != np.uint8:
            raise ValueError("Unexpected feature layout from the fitted bin mapper")
        raw = self._score(packed, bins, int(model._bin_mapper.missing_values_bin_idx_), self.device)
        self.calls.append({"rows": len(bins), "features": bins.shape[1], "trees": len(model._predictors)})
        return raw

    def audit(self):
        return {"device": self.device, "classifiers": list(self.calls)}
