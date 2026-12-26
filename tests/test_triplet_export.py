"""Model identity, numeric traversal, provenance and validation for inference-only copies."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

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


def test_numeric_cpu_inference_skips_image_and_training_imports(tmp_path):
    """Use a fresh interpreter so imports by earlier tests cannot mask a regression."""
    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(tmp_path, with_identities=True)
    fit, fast = tmp_path / "fit", tmp_path / "numeric"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, verify_delays=True)
    export_triplets(fit, fast)
    raw = tmp_path / "raw-0.parquet"
    run = tmp_path / "predicted"
    code = """
import sys
from pathlib import Path
from ra3d.cli import main
from ra3d.combined import CombinedDetector
from ra3d.review import create_app

assert main(sys.argv[1:]) == 0
output = Path(sys.argv[-1])
raw = Path(sys.argv[sys.argv.index("--tracks") + 1])
app = create_app(output / "predictions.parquet", raw, output / "review")
assert app.test_client().get("/").status_code == 200
for name in ("torch", "skops", "ra3d.acquisition", "ra3d.workflow", "ra3d.training"):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "infer-triplets",
            "--model",
            str(fast),
            "--tracks",
            str(raw),
            "--scene-id",
            "0",
            "--cpu-threads",
            "1",
            "--measurement-first-plane-um",
            "74900",
            "--event-origin-um",
            "74900",
            "--blend-velocity",
            "--downrank-duplicates",
            "--compact",
            "--output",
            str(run),
        ],
        check=True,
    )
    assert not read_table(run / "predictions.parquet").empty


def test_cpu_thread_budget_reaches_triplet_motion_windows(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from ra3d import triplet_model

    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(tmp_path)
    fit = tmp_path / "fit"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, verify_motion=True)
    export_triplets(fit, tmp_path / "export")
    detector = TripletDetector(tmp_path / "export")
    tracks = read_table(tmp_path / "raw-0.parquet")
    motion = Mock(wraps=triplet_model.verification_features)
    monkeypatch.setattr(triplet_model, "verification_features", motion)
    options = dict(calibration=PLANES, scene_id=0, refine_position=True)
    serial, _ = detector.predict(tracks, cpu_threads=1, **options)
    parallel, _ = detector.predict(tracks, cpu_threads=3, **options)
    pd.testing.assert_frame_equal(parallel, serial, check_exact=True)
    assert [call.kwargs["workers"] for call in motion.call_args_list] == [1, 3]
    assert motion.call_args.args[3].motion_fit is None


def test_original_triplet_fit_keeps_the_type_allowlist(tmp_path, monkeypatch):
    import skops.io as sio
    from ra3d.triplet_model import _load_classifier

    file = tmp_path / "model.skops"
    file.write_bytes(b"test")
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **kw: ["unrecognized.Estimator"])
    monkeypatch.setattr(sio, "load", lambda *a, **kw: pytest.fail("Untrusted object passed to load"))
    with pytest.raises(ValueError, match="Unsupported objects"):
        _load_classifier(file, {"weights_sha256": sha256(file)}, {})


def test_track_install_hint_only_handles_missing_full_dependencies(monkeypatch, capsys):
    from ra3d import cli

    def missing(args):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(cli, "run", missing)
    command = ["inspect-triplets", "--model", "model"]
    for name in ("skops", "torch"):
        assert cli.main(command) == 2
        message = capsys.readouterr().err
        assert name in message and "python -m pip install ." in message and "deployment.json" in message
    name = "ra3d.internal_error"
    with pytest.raises(ModuleNotFoundError):
        cli.main(command)


@pytest.mark.parametrize(
    "version, options",
    [
        (1, {}),
        (2, dict(verify_motion=True)),
        (3, dict(augment_measurements=True)),
        (4, dict(learn_offsets=True)),
        (5, dict(score_identities=True)),
        (6, dict(verify_delays=True)),
    ],
)
def test_deployment_keeps_model_hash_scores_coordinates_and_review_files(tmp_path, version, options):
    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(tmp_path, with_identities=version >= 5)
    fit, fast = tmp_path / "fit", tmp_path / "inference"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, **options)
    assert main(["export-triplets", "--model", str(fit), "--output", str(fast)]) == 0
    assert {f.name for f in fast.iterdir()} == {"triplets.json", "deployment.json", "trees.safetensors"}
    assert (fit / "triplets.json").read_bytes() == (fast / "triplets.json").read_bytes()
    detector = TripletDetector(fast)
    assert detector.config["schema"] == f"ra3d.triplets.v{version}"
    report = detector.summary()
    assert report["storage"] == "numeric"
    assert report["training_calibration"] == vars(PLANES)
    assert [group["scenes"] for group in report["training_recordings"]] == [[0, 1, 2]]
    assert report["triplet_features"] == 115
    assert report["motion_features"] == (277 if version >= 2 else 0)
    flags = report["supported_model_options"]
    assert ("--refine-position" in flags) == (version in (2, 3))
    assert ("--blend-velocity" in flags) == (version >= 4)
    assert ("--downrank-duplicates" in flags) == (version >= 4)
    assert ("--suggest-identities" in flags) == (version >= 5)
    assert ("--rescorer" in flags) == (version == 6)
    assert ("--onset-model" in flags) == (version == 6)
    assert report["rescorer_sha256"] is None
    assert report["onset_sha256"] is None
    if version >= 4:
        assert detector.offsets["exact"] is True
    assert (detector.identity is not None) == (version >= 5)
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
    if version < 4:
        with pytest.raises(ValueError, match="--downrank-duplicates"):
            detector.predict(read_table(raw), downrank_duplicates=True, **kwargs)
    if version >= 5:
        assert "identity_score" in empty
        pred = read_table(tmp_path / "copy/predictions.parquet")
        assert pred.identity_score.between(0, 1).all()
        options = dict(kwargs, suggest_identities=True)
        blank, meta = detector.predict(read_table(raw).iloc[:1], **options)
        assert blank.empty and meta["identity_suggestions"]["suggested_events"] == 0
        fitted, _ = TripletDetector(fit).predict(read_table(raw), **options)
        numeric, _ = detector.predict(read_table(raw), **options)
        pd.testing.assert_frame_equal(numeric, fitted, check_exact=True)
        pd.testing.assert_frame_equal(numeric[list(pred)], pred, check_exact=True)
    else:
        with pytest.raises(ValueError, match="identity model"):
            detector.predict(read_table(raw), suggest_identities=True, **kwargs)
    if version == 6:
        path = fast / "trees.safetensors"
        tensors = load(path.read_bytes())
        del tensors["delayed.feature"]
        path.write_bytes(save(tensors))
        manifest = json.loads((fast / "deployment.json").read_text())
        manifest["weights_sha256"] = sha256(path)
        write_json(manifest, fast / "deployment.json")
        with pytest.raises(ValueError, match="delayed.feature"):
            TripletDetector(fast)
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


@pytest.mark.parametrize("verify_delays", [False, True])
def test_identity_head_preserves_v4_geometry_scores_and_nested_exclusions(tmp_path, verify_delays):
    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(tmp_path, with_identities=True)
    reference, model = tmp_path / "reference", tmp_path / "scored"
    train_triplets(project, reference, calibration=PLANES, cpu_threads=1, learn_offsets=True, validate=True)
    assert (
        main(
            [
                "train-triplets",
                "--project",
                str(project),
                "--output",
                str(model),
                "--verify-delays" if verify_delays else "--score-identities",
                "--save-fold-models",
                "--cpu-threads",
                "1",
                "--measurement-first-plane-um",
                "74900",
                "--event-origin-um",
                "74900",
            ]
        )
        == 0
    )
    for scene in range(3):
        path = f"folds/scene{scene}.parquet"
        held = read_table(model / path)
        pd.testing.assert_frame_equal(
            held.drop(columns="identity_score"), read_table(reference / path), check_exact=True
        )
        assert held.identity_score.between(0, 1).all()
        detector = TripletDetector(model / f"folds/scene{scene}")
        assert scene not in detector.config["training_scenes"]
        for key, info in detector.config["scenes"].items():
            assert info["motion"]["verified_triplets"] > 0
            if verify_delays:
                # All children are one frame from the parents. There is no intervening contact time.
                assert info["motion"]["additional_delayed"] == 0
            assert info["motion"]["initial_training_scenes"] == [
                s for s in range(3) if s not in (scene, int(key))
            ]
        replay, audit = detector.predict(
            read_table(tmp_path / f"raw-{scene}.parquet"), scene_id=scene, calibration=PLANES, cpu_threads=1
        )
        pd.testing.assert_frame_equal(replay, held, check_exact=True)
        assert audit["identity_scores"] == len(held)
        if verify_delays:
            assert audit["delayed_verification"]["children"] == audit["unique_children"]
    manifest = json.loads((model / "triplets.json").read_text())
    if verify_delays:
        delayed = manifest["delayed"]
        write_json({k: v for k, v in manifest.items() if k != "delayed"}, model / "triplets.json")
        with pytest.raises(ValueError, match="delay configuration"):
            TripletDetector(model)
        bad = dict(delayed, recipe=dict(delayed["recipe"], additional_weight=1))
        write_json(dict(manifest, delayed=bad), model / "triplets.json")
        with pytest.raises(ValueError, match="delay recipe"):
            TripletDetector(model)
        write_json(dict(manifest, delayed=dict(delayed, weights_sha256="0" * 64)), model / "triplets.json")
        with pytest.raises(ValueError, match="checksum"):
            TripletDetector(model)
    write_json({k: v for k, v in manifest.items() if k != "identity"}, model / "triplets.json")
    with pytest.raises(ValueError, match="identity configuration"):
        TripletDetector(model)
    manifest["identity"]["weights_sha256"] = "0" * 64
    write_json(manifest, model / "triplets.json")
    with pytest.raises(ValueError, match="checksum"):
        TripletDetector(model)


def test_identity_head_requires_training_observation_mappings(tmp_path):
    project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"](tmp_path)
    with pytest.raises(ValueError, match="observation mapping"):
        train_triplets(project, tmp_path / "fit", calibration=PLANES, cpu_threads=1, score_identities=True)


def test_replay_delayed_folds_with_velocity_at_fixed_review_budgets(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    stress = runpy.run_path(str(examples / "stress_triplets.py"))["stress"]
    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(tmp_path, with_identities=True)
    model = tmp_path / "delayed"
    train_triplets(
        project, model, calibration=PLANES, cpu_threads=1, verify_delays=True, save_fold_models=True
    )
    options = dict(
        project=project, model=model, cpu_threads=1, output=tmp_path / "stress", blend_velocity=True
    )
    with pytest.raises(ValueError, match="refine-position"):
        stress(**options, refine_position=True)
    report = stress(**options, review_budgets=[0, 5, 30])
    assert report["blend_velocity"]
    assert "velocity_blend" in report["scenes"][0]["clean"]
    for row in report["summaries"].values():
        for metric in ("projected", "strict_3d"):
            budgets = row["metrics"]["review_budgets"][metric]
            assert [item["budget"] for item in budgets] == [0, 5, 30]
            assert all(
                item["matched_events"] <= item["predicted_events"] <= item["budget"] for item in budgets
            )
            assert budgets[-1]["predicted_events"] == row["metrics"]["predicted_events"]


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
                if method == "predict_proba":
                    np.testing.assert_array_equal(fit.decision_function(x), copy.decision_function(x))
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
        with pytest.raises(ValueError, match="numeric tree"):
            NumericForest(bad, "x", ["a", "b"], params)
    for bad in [np.zeros((1, 5), dtype=np.float32), np.zeros((1, 4), dtype=np.float64)]:
        with pytest.raises(ValueError, match="tensor"):
            NumericForest({**tensors, "x.value": bad}, "x", ["a", "b"], params)
