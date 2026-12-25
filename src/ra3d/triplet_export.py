"""Inference-only, numeric copies of fitted triplet detectors."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save

from .config import GEOMETRY_COLUMNS
from .io import write_json
from .numeric_trees import NumericForest, _encode, _take
from .triplet_delays import DelayedVerifier
from .triplet_offsets import OFFSET_RECIPE

_FORMAT = "ra3d.triplet-trees.v1"
_FILENAME = "trees.safetensors"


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
        if "delayed" in config:
            extra = NumericForest(tensors, "delayed", columns, config["delayed"]["recipe"]["parameters"])
            verifier = DelayedVerifier(verifier, extra)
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
    names = ("triplets.skops", "motion.skops", "offsets.skops", "identity.skops", "delayed.skops")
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
    if isinstance(detector.verifier, DelayedVerifier):
        _encode(tensors, "motion", detector.verifier.original)
        _encode(tensors, "delayed", detector.verifier.delayed)
    elif detector.verifier is not None:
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
