"""A supplementary proposal classifier cannot consume the recording being validated."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import load, save
from scipy.special import expit, logit
import yaml

from ra3d.cli import main
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json
from ra3d.triplet_export import export_triplets
from ra3d.triplet_model import TripletDetector, infer_triplets, train_triplets
from ra3d.triplet_motion import EVIDENCE_FLOOR
from ra3d.triplet_rescorer import TripletRescorer, train_triplet_rescorer

PLANES = DepthCalibration(74900, 74900)


def test_only_rescore_supported_rows_and_average_original_logits():
    # The sigmoid of logit(0.001) can round to just below the evidence floor.
    values = np.array([-100.0, np.nextafter(logit(EVIDENCE_FLOOR), np.inf), 800.0, 2.0])
    values.flags.writeable = False
    features = pd.DataFrame({"x": [3.0, 5.0, 8.0, 9.0]}, index=[4, 8, 11, 14])
    first = SimpleNamespace(decision_function=lambda x: values)

    def second(x, *, accelerator):
        assert accelerator is None
        assert x.index.tolist() == [8, 11, 14]
        return np.array([0.0, -802.0, -40.0])

    rescorer = TripletRescorer(SimpleNamespace(decision_function=second), {})
    scores, n = rescorer.score(first, features)
    assert n == 3
    np.testing.assert_array_equal(scores, expit([-100.0, values[1] * 0.5, -1.0, -19.0]))
    assert scores[-1] < EVIDENCE_FLOOR
    assert rescorer.score(first, features.iloc[:0])[1] == 0
    small = SimpleNamespace(decision_function=lambda x: np.array([-20.0]))
    assert rescorer.score(small, features.iloc[:1])[1] == 0


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("rescorer")
    make_project = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make_project(root, with_identities=True)
    fit, numeric, extra = root / "fit", root / "numeric", root / "extra"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, verify_delays=True, save_fold_models=True)
    export_triplets(fit, numeric)
    assert (
        main(
            [
                "train-triplet-rescorer",
                "--model",
                str(numeric),
                "--project",
                str(project),
                "--output",
                str(extra),
                "--cpu-threads",
                "1",
            ]
        )
        == 0
    )
    return root, project, fit, numeric, extra


def test_inspect_triplets_checks_rescorer_and_groups_units(models, capsys):
    _, _, fit, numeric, extra = models
    capsys.readouterr()
    cmd = ["inspect-triplets", "--model", str(fit), "--rescorer", str(extra)]
    assert main(cmd) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model_sha256"] == sha256(numeric / "triplets.json")
    assert report["rescorer_sha256"] == sha256(extra / "weights.safetensors")
    assert report["storage"] == "skops"
    assert report["delayed_verification"] and report["learned_offsets"] and report["identity_scores"]
    assert main(["inspect-triplets", "--model", str(fit / "folds/scene0"), "--rescorer", str(extra)]) == 2
    assert "mismatch" in capsys.readouterr().err
    detector = TripletDetector(numeric)
    detector.config["scenes"]["1"]["units"]["fps"] = 1234
    first, second = detector.summary()["training_recordings"]
    assert first["scenes"] == [0, 2]
    assert second["scenes"] == [1] and second["units"]["fps"] == 1234
    detector.config["training_scenes"].append(1)
    with pytest.raises(ValueError, match="Inconsistent triplet training recordings"):
        detector.summary()
    detector.config["training_scenes"].pop()
    del detector.config["scenes"]["1"]["units"]["fps"]
    with pytest.raises(ValueError, match="Incomplete triplet training units"):
        detector.summary()


def test_cli_audit_matches_fitted_and_numeric_reuse(models, tmp_path):
    root, _, fit, numeric, extra = models
    tracks = root / "raw-0.parquet"
    assert (
        main(
            [
                "infer-triplets",
                "--tracks",
                str(tracks),
                "--model",
                str(numeric),
                "--rescorer",
                str(extra),
                "--scene-id",
                "0",
                "--measurement-first-plane-um",
                "74900",
                "--event-origin-um",
                "74900",
                "--cpu-threads",
                "1",
                "--blend-velocity",
                "--suggest-identities",
                "--compact",
                "--output",
                str(tmp_path / "run"),
            ]
        )
        == 0
    )
    record = json.loads((tmp_path / "run/run.json").read_text())
    audit = record["audit"]["rescorer"]
    assert audit["training_scenes"] == [0, 1, 2]
    assert audit["model_sha256"] == sha256(fit / "triplets.json")
    assert audit["weights_sha256"] == sha256(extra / "weights.safetensors")
    assert 0 < audit["rescored_triplets"] <= record["audit"]["triplets"]
    detector = TripletDetector(fit, rescorer=extra)
    kwargs = dict(scene_id=0, calibration=PLANES, cpu_threads=1, blend_velocity=True, suggest_identities=True)
    fitted = infer_triplets(tracks, detector, tmp_path / "again", **kwargs)
    assert fitted["predictions_sha256"] == record["predictions_sha256"]
    assert fitted["audit"]["rescorer"] == audit
    blank, details = detector.predict(read_table(tracks).iloc[:1], **kwargs)
    assert blank.empty and details["rescorer"]["rescored_triplets"] == 0
    with pytest.raises(ValueError, match="constructing"):
        infer_triplets(tracks, detector, tmp_path / "twice", rescorer=extra, **kwargs)
    _, details = TripletDetector(numeric).predict(read_table(tracks), **kwargs)
    assert "rescorer" not in details


def test_omitted_and_validation_recordings_need_no_files(models, tmp_path):
    root, project, fit, numeric, extra = models
    fold = fit / "folds/scene0"
    config = yaml.safe_load(project.read_text())
    omitted = config["scenes"][0]
    for key in ["candidate_tracks", "mapping", "truth", "acquisition"]:
        omitted[key] = f"not-available-{key}"
    reduced = root / "omitted.yaml"
    reduced.write_text(yaml.safe_dump(config))
    output = tmp_path / "fold"
    steps = []
    spec = train_triplet_rescorer(fold, reduced, output, cpu_threads=1, progress=steps.append)
    assert spec["training_scenes"] == [1, 2]
    assert {(x["scene"], x["case"]) for x in steps} == {
        (s, k) for s in [1, 2] for k in ["clean", "diameter", "all"]
    }
    assert spec["rows"] == sum(x["rows"] for x in steps)
    assert spec["positives"] == sum(x["positives"] for x in steps)
    TripletDetector(fold, rescorer=output)
    for wrong, supplement in [(numeric, output), (fold, extra)]:
        with pytest.raises(ValueError, match="mismatch"):
            TripletDetector(wrong, rescorer=supplement)
    with pytest.raises(FileExistsError):
        train_triplet_rescorer(fold, project, output)
    with pytest.raises(ValueError, match="thread count"):
        train_triplet_rescorer(fold, project, output, cpu_threads=0)


@pytest.mark.parametrize("field", ["units", "mapping", "truth"])
def test_training_rejects_different_inputs(models, tmp_path, field):
    root, project, _, numeric, _ = models
    config = yaml.safe_load(project.read_text())
    first = config["scenes"][0]
    first[field] = {"fps": 1000.0} if field == "units" else "raw-0.parquet"
    if field == "truth":
        first[field] = "map-0.parquet"
    changed = root / f"different-{field}.yaml"
    changed.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="inputs or units differ"):
        train_triplet_rescorer(numeric, changed, tmp_path / "extra", cpu_threads=1)
    assert not (tmp_path / "extra").exists()


def test_rescorer_checks_recipe_bytes_and_tensor_schema(models, tmp_path):
    _, _, _, numeric, extra = models
    weights = tmp_path / "weights.safetensors"
    data = (extra / weights.name).read_bytes()
    weights.write_bytes(data)
    meta = tmp_path / "rescorer.json"
    spec = json.loads((extra / meta.name).read_text())
    write_json(dict(spec, recipe=dict(spec["recipe"], evidence_floor=0.0)), meta)
    with pytest.raises(ValueError, match="mismatch"):
        TripletDetector(numeric, rescorer=tmp_path)
    write_json(spec, meta)
    weights.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        TripletDetector(numeric, rescorer=tmp_path)
    write_json(dict(spec, weights_sha256=sha256(weights)), meta)
    with pytest.raises(ValueError, match="Invalid numeric"):
        TripletDetector(numeric, rescorer=tmp_path)
    weights.write_bytes(save(dict(load(data), extra=np.array([5]))))
    write_json(dict(spec, weights_sha256=sha256(weights)), meta)
    with pytest.raises(ValueError, match="Unexpected triplet rescorer tensors"):
        TripletDetector(numeric, rescorer=tmp_path)


def test_training_all_folds_reuses_examples_and_replays_excluded_models(models, tmp_path):
    _, project, fit, numeric, extra = models
    output = tmp_path / "rescorers"
    with pytest.raises(ValueError, match="save-fold-models"):
        train_triplet_rescorer(numeric, project, output, cpu_threads=1, save_fold_models=True)
    calls = []
    train_triplet_rescorer(fit, project, output, cpu_threads=1, save_fold_models=True, progress=calls.append)
    assert sum(log["stage"] == "rescorer" for log in calls) == 9
    assert [log["scene"] for log in calls if log["stage"] == "omitted"] == [0, 1, 2]
    path = "weights.safetensors"
    assert sha256(output / path) == sha256(extra / path)
    separate = tmp_path / "separate"
    train_triplet_rescorer(fit / "folds/scene0", project, separate, cpu_threads=1)
    assert sha256(output / "folds/scene0" / path) == sha256(separate / path)
    example = Path(__file__).parents[1] / "examples/stress_triplets.py"
    stress = runpy.run_path(str(example))["stress"]
    report = stress(
        project=project,
        model=fit,
        rescorer=output,
        cpu_threads=1,
        output=tmp_path / "audit",
        blend_velocity=True,
        review_budgets=[3, 6],
    )
    for scene, cases in report["scenes"].items():
        for entry in cases.values():
            cfg = entry["rescorer"]
            assert cfg["training_scenes"] == [s for s in range(3) if s != scene]
            assert cfg["model_sha256"] == sha256(fit / f"folds/scene{scene}/triplets.json")
            assert entry["unique_children"] <= cfg["rescored_triplets"] <= entry["candidates"]
    wrong = output / "folds/scene0/rescorer.json"
    wrong.write_bytes((extra / "rescorer.json").read_bytes())
    with pytest.raises(ValueError, match="mismatch"):
        stress(project=project, model=fit, rescorer=output, cpu_threads=1, output=tmp_path / "invalid")
