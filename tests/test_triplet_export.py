"""Model identity, numeric traversal, provenance and validation for inference-only copies."""

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import load, save
from threadpoolctl import threadpool_limits

from ra3d.cli import main
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json
from ra3d.triplet_export import NumericForest, _encode, export_triplets
from ra3d.triplet_model import TripletDetector, infer_triplets, train_triplets

PLANES = DepthCalibration(74900, 74900)


@pytest.mark.parametrize(
    "version, options",
    [
        (1, {}),
        (2, dict(verify_motion=True)),
        (3, dict(augment_measurements=True)),
        (4, dict(learn_offsets=True)),
    ],
)
def test_deployment_keeps_model_hash_scores_coordinates_and_review_files(tmp_path, version, options):
    project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"](tmp_path)
    fit, fast = tmp_path / "fit", tmp_path / "inference"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, **options)
    assert main(["export-triplets", "--model", str(fit), "--output", str(fast)]) == 0
    assert {f.name for f in fast.iterdir()} == {"triplets.json", "deployment.json", "trees.safetensors"}
    assert (fit / "triplets.json").read_bytes() == (fast / "triplets.json").read_bytes()
    detector = TripletDetector(fast)
    assert detector.config["schema"] == f"ra3d.triplets.v{version}"
    if version == 4:
        assert detector.offsets["exact"] is True
    raw = tmp_path / "raw-0.parquet"
    kwargs = dict(scene_id=0, calibration=PLANES, cpu_threads=1, refine_position=version in (2, 3))
    a = infer_triplets(raw, fit, tmp_path / "original", **kwargs)
    b = infer_triplets(raw, detector, tmp_path / "copy", **kwargs)
    assert a["rows"] == b["rows"] > 0
    assert a["predictions_sha256"] == b["predictions_sha256"]
    assert a["model_sha256"] == b["model_sha256"] == b["deployment"]["model_sha256"]
    assert b["deployment"]["weights_sha256"] == sha256(fast / "trees.safetensors")
    assert (tmp_path / "original/predictions.csv").read_bytes() == (
        tmp_path / "copy/predictions.csv"
    ).read_bytes()
    empty, _ = detector.predict(read_table(raw).iloc[:1], **kwargs)
    assert empty.empty
    if version == 1:
        with pytest.raises(FileExistsError, match="empty"):
            export_triplets(fit, fast)
        with pytest.raises(ValueError, match="original fitted"):
            export_triplets(fast, tmp_path / "again")
        (fast / "triplets.skops").touch()
        with pytest.raises(ValueError, match="separate"):
            TripletDetector(fast)
        (fast / "triplets.skops").unlink()
        path = fast / "trees.safetensors"
        original = path.read_bytes()
        path.write_bytes(original + b"x")
        with pytest.raises(ValueError, match="checksum"):
            TripletDetector(fast)
        tensors = load(original)
        tensors["unexpected"] = np.array([1])
        path.write_bytes(save(tensors))
        manifest = json.loads((fast / "deployment.json").read_text())
        manifest["weights_sha256"] = sha256(path)
        write_json(manifest, fast / "deployment.json")
        with pytest.raises(ValueError, match="Unexpected triplet tensors"):
            TripletDetector(fast)
        manifest["model_sha256"] = "0" * 64
        write_json(manifest, fast / "deployment.json")
        with pytest.raises(ValueError, match="checksum"):
            TripletDetector(fast)


def test_export_preserves_nonconstant_frame_classifier_and_continuous_models():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(650, 5)), columns=list("abcde"))
    frame.loc[::4, "a"] = np.nan
    target = frame.a.fillna(0.0) - frame.d
    frame.loc[::3, "b"] = np.nan
    params = dict(max_iter=12, max_leaf_nodes=7, early_stopping=False, random_state=6)
    with threadpool_limits(1):
        for cls, y, method in [
            (HistGradientBoostingRegressor, target, "predict"),
            (HistGradientBoostingClassifier, target.ge(0), "predict_proba"),
        ]:
            fit = cls(**params).fit(frame, y)
            tensors = {}
            _encode(tensors, "test", fit)
            copy = NumericForest(load(save(tensors)), "test", list(frame), params)
            for dtype in (np.float32, np.float64):
                x = frame.astype(dtype)
                np.testing.assert_array_equal(getattr(fit, method)(x), getattr(copy, method)(x), strict=True)
            with pytest.raises(ValueError, match="feature names"):
                copy.predict(frame[frame.columns[::-1]])


def test_reject_unsafe_splits_and_tensor_shapes_before_tree_traversal():
    params = dict(max_iter=1, max_leaf_nodes=3)
    tensors = {
        "x.baseline": np.array([0.0]),
        "x.feature": np.array([[0, -1, 1, -1, -1]], dtype=np.int16),
        "x.value": np.array([[0.0, 2.0, np.inf, 3.0, 4.0]]),
        "x.left": np.array([[1, 0, 3, 0, 0]], dtype=np.uint8),
        "x.right": np.array([[2, 0, 4, 0, 0]], dtype=np.uint8),
        "x.missing_go_to_left": np.array([[1, 0, 0, 0, 0]], dtype=np.uint8),
    }
    copy = NumericForest(tensors.copy(), "x", ["a", "b"], params)
    x = pd.DataFrame(dict(a=[np.nan, 0.0, 1.0, 2.0], b=[0.0, np.nan, np.inf, np.nan]))
    np.testing.assert_array_equal(copy.predict(x), [2, 2, 3, 4])
    for field, index, value in [
        ("left", 0, 0),
        ("left", 0, 4),
        ("left", 2, 2),
        ("right", 2, 5),
        ("feature", 2, -2),
        ("feature", 0, 2),
        ("value", 1, np.inf),
        ("value", 0, np.nan),
        ("missing_go_to_left", 0, 2),
        ("right", 4, 1),
    ]:
        bad = {k: a.copy() for k, a in tensors.items()}
        bad["x." + field][0, index] = value
        with pytest.raises(ValueError, match="triplet"):
            NumericForest(bad, "x", ["a", "b"], params)
    for bad in [np.zeros((1, 5), dtype=np.float32), np.zeros((1, 4), dtype=np.float64)]:
        with pytest.raises(ValueError, match="tensor"):
            NumericForest({**tensors, "x.value": bad}, "x", ["a", "b"], params)
