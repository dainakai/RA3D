"""A proposed child can look like a merger several frames before contact."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json
import runpy

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import load, save
import yaml

from ra3d._core.windows import TrackIndex
from ra3d.cli import main
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json
from ra3d.onset_training import _training_rows, train_triplet_onset
from ra3d.triplet_export import export_triplets
from ra3d.triplet_fusion import _downrank_duplicates, combine_triplets, restore_triplet_order
from ra3d.triplet_model import TripletDetector, infer_triplets, train_triplets
from ra3d.triplet_onset import (
    ONSET_COLUMNS,
    ONSET_FEATURES,
    ONSET_FILE,
    _REUSE,
    _TIMES,
    adjust_onset,
    onset_features,
    validate_onset,
)
from ra3d.triplet_rescorer import train_triplet_rescorer

PLANES = DepthCalibration(74900, 74900)


def sample(frame=20):
    raw = pd.DataFrame(
        dict(
            track_id=8,
            frame=[frame + i for i in (-2, -1, 0, 2, 4, 5)],
            x=[96.0, 98.0, 100.0, 104.0, 114.0, 115.0],
            y=40.0,
            z=8.0,
            diameter_px=[14.0, 14.0, 14.0, 14.0, 16.0, 16.0],
        )
    )
    q = pd.DataFrame(
        [
            dict(
                candidate_frame=frame,
                child_frame=frame,
                parent_frame=frame - 3,
                child_track_id=8,
                x_um=1000.0,
                y_um=400.0,
                z_um=700.0,
                exact_frame_score=0.2,
                score=0.7,
            )
        ]
    )
    fields = dict.fromkeys(_REUSE, 0.0)
    for fit in ("fit12", "fit26"):
        for key in (*_TIMES, "split_gain", "split_spread"):
            fields[f"{fit}_{key}"] = 0.0
    for role in "abc":
        fields[f"raw_{role}_velocity_x"] = 20.0
        fields[f"raw_{role}_velocity_y"] = 0.0
    fields.update(raw_a_to_end=-1, raw_b_to_end=5, raw_small=100.0, raw_large=140.0, raw_lag=3, q_prior=0.25)
    return TrackIndex(raw), q, pd.DataFrame([fields])


def mock_onset(shift=3, score=0.8):
    def predict(f, *, accelerator):
        p = np.where(f["shift"] == shift, score, 0.25)
        return np.column_stack([1 - p, p])

    return SimpleNamespace(model=SimpleNamespace(predict_proba=predict), manifest={})


@pytest.mark.parametrize("frame", [20, 2**53 + 13, 2**63 - 6])
def test_shift_features_keep_integer_origin_and_interpolate_gaps(frame):
    index, q, x = sample(frame)
    f, owner, shift, loc = onset_features(index, q, x, Units(), frame + 5)
    assert len(f.columns) == 80 and list(f) == ONSET_FEATURES
    assert not {"frame", "track_id", "scene_id", "exact", "score"}.intersection(f)
    assert shift.tolist() == list(range(-2, 6)) and (owner == 0).all()
    # Between observations at 104 and 114 pixels, estimate 109 pixels.
    np.testing.assert_array_equal(loc[shift == 3], [[1090.0, 400.0]])
    assert f.loc[f["shift"] == 3, "missing_before"].item() == 1
    assert f.loc[f["shift"] == 3, "missing_after"].item() == 1
    truth = pd.DataFrame([dict(frame=frame + 3, x_um=1090.0, y_um=400.0, z_um=700.0)])
    [(rows, y, w)] = list(_training_rows(index, q, x, truth, Units(), 0.25))
    pd.testing.assert_frame_equal(f, rows)
    np.testing.assert_array_equal(y, shift == 3)
    np.testing.assert_allclose(w, 0.25 * (0.2 + 0.5))
    for bad in [
        truth.assign(x_um=1300.0),
        truth.assign(z_um=1500.0),
        truth.assign(frame=frame - 3),
        truth.iloc[:0],
    ]:
        assert not list(_training_rows(index, q, x, bad, Units(), 1.0))
    changed, meta = adjust_onset(q, x, index, Units(), frame + 5, mock_onset())
    assert meta == dict(checked=1, proposals=8, moved=1)
    assert changed.candidate_frame.item() == frame + 3 and changed.prior_contact_frame.item() == frame
    assert changed.x_um.item() == 1090 and changed.prior_contact_x_um.item() == 1000.0
    validate_onset(changed)


def test_onset_selectivity_and_preserved_rows(monkeypatch):
    from ra3d import triplet_onset

    monkeypatch.setattr(triplet_onset, "_BLOCK", 1)
    index, q, x = sample()
    q = pd.concat([q] * 4, ignore_index=True).assign(
        score=[0.009, 0.01, 0.02, 0.7], exact_frame_score=[0.0, 0.98, 0.99, 0.1]
    )
    x = pd.concat([x] * 4)
    out, info = adjust_onset(q, x, index, Units(), 25, mock_onset())
    assert info["checked"] == info["moved"] == 2
    assert out.candidate_frame.tolist() == [20, 23, 20, 23]
    assert out.onset_margin.isna().tolist() == [True, False, True, False]
    same = ["child_track_id", "score", "child_frame", "parent_frame", "z_um", "exact_frame_score"]
    pd.testing.assert_frame_equal(q[same], out[same])
    validate_onset(out)
    ranked, _ = _downrank_duplicates(out.assign(candidate_id=list("abcd"), review_rank=[1, 2, 3, 4]))
    assert (ranked.onset_margin.notna() & (ranked.score < 0.01)).any()
    validate_onset(ranked)
    with pytest.raises(ValueError, match="before duplicate"):
        validate_onset(ranked.assign(score_before_competition=0.0))
    for model in (mock_onset(2), mock_onset(-1), mock_onset(3, 0.5)):
        result, stats = adjust_onset(q, x, index, Units(), 25, model)
        assert stats["checked"] == 2 and stats["moved"] == 0
        pd.testing.assert_frame_equal(q, result[q.columns])
    assert adjust_onset(q, x, index, Units(), 22, mock_onset())[1]["checked"] == 0
    with pytest.raises(ValueError, match="Invalid onset scores"):
        adjust_onset(q, x, index, Units(), 25, mock_onset(score=np.nan))
    with pytest.raises(ValueError, match="Missing observed child"):
        onset_features(index, q.assign(candidate_frame=21), x, Units(), 25)


@pytest.mark.parametrize("keep", [True, False])
def test_fusion_keeps_only_supported_onset_evidence(keep):
    api = runpy.run_path(str(Path(__file__).with_name("test_triplet_fusion.py")))
    base, q = api["sample"]()
    q = q.assign(
        child_frame=q.candidate_frame,
        child_x_um=q.x_um,
        child_y_um=q.y_um,
        child_z_um=q.z_um,
        offset_xy_weight=0.5,
        exact_frame_score=0.7,
        prior_contact_frame=q.candidate_frame,
        prior_contact_x_um=q.x_um,
        prior_contact_y_um=q.y_um,
        onset_margin=0.55,
    )
    q.loc[0, "candidate_frame"] += 3
    q.loc[0, "x_um"] += 10
    merged = combine_triplets(base, q, keep_alternatives=keep, **api["KW"])[0]
    assert merged.loc[merged.triplet_action == "original", ONSET_COLUMNS].isna().all().all()
    moved = merged.loc[merged.triplet_frame == 24]
    assert len(moved) == 1 and moved.prior_contact_frame.item() == 21
    assert moved.triplet_x_um.item() == 1010 and moved.prior_contact_x_um.item() == 1000
    for bad in [
        q.assign(onset_margin=0.25),
        q.assign(onset_margin=np.nan),
        q.drop(columns="prior_contact_frame"),
    ]:
        with pytest.raises(ValueError, match="onset"):
            combine_triplets(base, bad, keep_alternatives=keep, **api["KW"])


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("onset")
    make = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))["make_project"]
    project = make(root, with_identities=True)
    fit, numeric, onset = root / "fit", root / "numeric", root / "onset"
    train_triplets(project, fit, calibration=PLANES, cpu_threads=1, verify_delays=True, save_fold_models=True)
    export_triplets(fit, numeric)
    assert (
        main(
            [
                "train-triplet-onset",
                "--model",
                str(fit),
                "--project",
                str(project),
                "--output",
                str(onset),
                "--cpu-threads",
                "1",
                "--save-fold-models",
            ]
        )
        == 0
    )
    return root, project, fit, numeric, onset


def test_onset_omissions_and_numeric_reuse(models, tmp_path, capsys):
    root, project, fit, numeric, onset = models
    capsys.readouterr()
    assert main(["inspect-triplets", "--model", str(numeric), "--onset-model", str(onset)]) == 0
    assert json.loads(capsys.readouterr().out)["onset_sha256"] == sha256(onset / ONSET_FILE)
    extra = tmp_path / "extra"
    train_triplet_rescorer(numeric, project, extra, cpu_threads=1)
    raw = root / "raw-0.parquet"
    options = dict(
        scene_id=0, calibration=PLANES, cpu_threads=1, blend_velocity=True, suggest_identities=True
    )
    det = TripletDetector(numeric, onset_model=onset, rescorer=extra)
    fitted = infer_triplets(raw, fit, tmp_path / "a", onset_model=onset, rescorer=extra, **options)
    fast = infer_triplets(raw, det, tmp_path / "b", **options)
    assert fitted["predictions_sha256"] == fast["predictions_sha256"]
    assert fitted["audit"]["onset"] == fast["audit"]["onset"]
    validate_onset(read_table(tmp_path / "b/predictions.parquet"))
    with pytest.raises(ValueError, match="standalone"):
        infer_triplets(
            raw, det, tmp_path / "conflict", base_run=tmp_path / "b", downrank_duplicates=True, **options
        )
    args = [
        "infer-triplets",
        "--tracks",
        str(raw),
        "--output",
        str(tmp_path / "ranked"),
        "--model",
        str(numeric),
        "--onset-model",
        str(onset),
        "--rescorer",
        str(extra),
        "--measurement-first-plane-um",
        "74900",
        "--event-origin-um",
        "74900",
        "--cpu-threads",
        "1",
        "--downrank-duplicates",
        "--blend-velocity",
        "--suggest-identities",
        "--compact",
    ]
    assert main(args) == 0
    ranked = read_table(tmp_path / "ranked/predictions.parquet")
    validate_onset(ranked)
    pd.testing.assert_frame_equal(
        restore_triplet_order(ranked), read_table(tmp_path / "b/predictions.parquet"), check_exact=True
    )
    blank, details = det.predict(read_table(raw).iloc[:1], downrank_duplicates=True, **options)
    assert blank.empty and details["duplicate_ranking"]["downranked"] == 0
    blank, details = det.predict(read_table(raw).iloc[:1], **options)
    assert blank.empty and details["onset"]["checked"] == 0
    assert all(k in blank for k in ONSET_COLUMNS)
    with pytest.raises(ValueError, match="constructing"):
        infer_triplets(raw, det, tmp_path / "c", onset_model=onset, **options)
    with pytest.raises(ValueError, match="mismatch"):
        TripletDetector(fit / "folds/scene0", onset_model=onset)


def test_saved_fold_omits_inputs_and_matches_separate_fit(models, tmp_path):
    root, project, fit, numeric, onset = models
    config = yaml.safe_load(project.read_text())
    for key in ("candidate_tracks", "truth", "mapping", "acquisition"):
        config["scenes"][0][key] = f"nonexistent-{key}"
    reduced = root / "onset-reduced.yaml"
    reduced.write_text(yaml.safe_dump(config))
    separate = tmp_path / "fold"
    calls = []
    spec = train_triplet_onset(fit / "folds/scene0", reduced, separate, cpu_threads=1, progress=calls.append)
    assert spec["training_scenes"] == [1, 2] and spec["rows"] > spec["positives"] > 0
    assert sha256(separate / ONSET_FILE) == sha256(onset / "folds/scene0" / ONSET_FILE)
    assert {c["scene"] for c in calls if c["stage"] == "onset_view"} == {1, 2}
    with pytest.raises(ValueError, match="save-fold-models"):
        train_triplet_onset(numeric, project, tmp_path / "missing", save_fold_models=True, cpu_threads=1)
    changed = yaml.safe_load(project.read_text())
    changed["scenes"][0]["units"] = {"fps": 200.0}
    bad = root / "bad-units.yaml"
    bad.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="inputs or units differ"):
        train_triplet_onset(numeric, bad, tmp_path / "bad", cpu_threads=1)
    stress = runpy.run_path(str(Path(__file__).parents[1] / "examples/stress_triplets.py"))["stress"]
    report = stress(
        project=project,
        model=fit,
        onset_model=onset,
        blend_velocity=True,
        cpu_threads=1,
        output=tmp_path / "stress",
    )
    for scene, cases in report["scenes"].items():
        for entry in cases.values():
            assert entry["onset"]["training_scenes"] == [s for s in range(3) if s != scene]


def test_fusion_comparison_replays_the_right_supplements(models, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from compare_triplets import _fold_predictions

    root, project, fit, _, onset = models
    rescorer = tmp_path / "rescorer"
    train_triplet_rescorer(fit, project, rescorer, cpu_threads=1, save_fold_models=True)
    manifest = json.loads((fit / "triplets.json").read_text())
    original = read_table(fit / "folds/scene0.parquet")
    raw = root / "raw-0.parquet"

    def replay(saved, **options):
        return _fold_predictions(fit, 0, manifest, raw, saved, PLANES, Units(), 1, **options)

    for extra in (None, rescorer):
        rows, audit = replay(original, onset_model=onset, rescorer=extra, blend_velocity=True)
        assert audit["fold_model_sha256"] == manifest["scenes"]["0"]["fold"]["model_sha256"]
        assert audit["onset"]["training_scenes"] == [1, 2]
        assert ("rescorer" in audit) == (extra is not None)
        if extra is not None:
            assert audit["rescorer"]["training_scenes"] == [1, 2]
        assert "velocity_blend" in audit and "prior_contact_frame" in rows
        assert "score_before_competition" not in rows
    with pytest.raises(AssertionError):
        replay(original.assign(score=-1.0), onset_model=onset, blend_velocity=False)


def test_refuse_wrong_onset_weights_or_recipe(models, tmp_path):
    _, _, _, numeric, onset = models
    meta = json.loads((onset / "onset.json").read_text())
    w = tmp_path / ONSET_FILE
    manifest = tmp_path / "onset.json"
    write_json(meta, manifest)
    w.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="mismatch"):
        TripletDetector(numeric, onset_model=tmp_path)
    w.write_bytes((onset / ONSET_FILE).read_bytes())
    write_json(dict(meta, features=meta["features"][::-1]), manifest)
    with pytest.raises(ValueError, match="mismatch"):
        TripletDetector(numeric, onset_model=tmp_path)
    items = load(w.read_bytes())
    items["extra"] = np.ones(1)
    w.write_bytes(save(items))
    write_json(dict(meta, weights_sha256=sha256(w)), manifest)
    with pytest.raises(ValueError, match="Unexpected onset tensors"):
        TripletDetector(numeric, onset_model=tmp_path)
