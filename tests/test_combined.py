"""Exercise the one-command recipe without requiring fitted weights in the source checkout."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ra3d import combined
from ra3d.cli import parser, run
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.tracks import read_tracks
from ra3d.triplet_fusion import combine_triplets


def recording():
    rows = [
        (tid, frame, 100.0 + frame, 50.0, 6.5 + frame / 20, 3.0)
        for tid in (10, 20, 30)
        for frame in range(12)
    ]
    return pd.DataFrame(rows[::-1], columns=["track_id", "frame", "x", "y", "z", "diameter_px"])


def proposals():
    common = dict(
        candidate_frame=[6],
        candidate_frame_raw=[6],
        x_um=[100.0],
        y_um=[20.0],
        z_um=[110.0],
        measurement_first_plane_um=[20000.0],
        event_origin_um=[20200.0],
        projection_spacing_um=[50.0],
        scene_id=[42],
    )
    base = pd.DataFrame(
        dict(
            **common,
            candidate_id="first",
            score=0.7,
            method="trajectory",
            vanished_track_id=10,
            survivor_track_id=20,
        )
    )
    children = pd.DataFrame(
        dict(
            **common,
            candidate_id="second",
            score=0.95,
            method="triplets",
            parent_frame=5,
            small_parent_track_id=10,
            large_parent_track_id=20,
            child_track_id=30,
        )
    )
    return base, children


UNITS = Units(4, 50, 2000, 512)
CAL = DepthCalibration(20000, 20200)
KW = dict(calibration=CAL, units=UNITS, cpu_threads=1, scene_id=42)


@pytest.fixture
def calls(monkeypatch):
    """Use the real smoother, calibration, fusion, track reader and output writers."""
    log = []

    class Parents:
        config = {"schema": "ra3d.triplets.v6"}
        model_sha256 = "parents"
        deployment = {"weights_sha256": "parent-weights"}

        def __init__(self, root, *, onset_model):
            log.append((root, onset_model))

        def predict(self, raw, **kwargs):
            log.append(("parents", raw, kwargs))
            return proposals()[1], {"onset": {"weights_sha256": "onset-weights"}}

    class Trajectory:
        config = {"schema": "ra3d.trajectory.v6"}

        def __init__(self, root, *, rank_reference):
            log.append((root, rank_reference))

        def predict(self, tracks, **kwargs):
            log.append(("trajectory", tracks, kwargs))
            return proposals()[0], {"model_sha256": "trajectory", "audit": {"rank_reference": {}}}

    monkeypatch.setattr(combined, "TripletDetector", Parents)
    monkeypatch.setattr(combined, "TrackDetector", Trajectory)
    return log


@pytest.mark.parametrize("alternatives", [False, True])
def test_combined_recording_matches_staged_fusion(tmp_path, calls, alternatives):
    raw = recording()
    link = tmp_path / "link"
    file = write_table(raw, link / "trajectory3d.parquet")
    write_json(
        dict(
            trajectory_sha256=sha256(file),
            pixel_pitch_um=4,
            slice_spacing_um=50,
            measurement_first_plane_um=20000,
        ),
        link / "ra3d_link.json",
    )
    out = tmp_path / "result"
    cli = [
        "infer-combined",
        "--link-run",
        str(link),
        "--models",
        "kit",
        "--scene-id",
        "42",
        "--fps",
        "2000",
        "--image-size-px",
        "512",
        "--event-origin-um",
        "20200",
        "--cpu-threads",
        "1",
        "--output",
        str(out),
    ]
    if alternatives:
        cli.extend(["--keep-alternatives", "--compact", "--stable-depth-features"])
    run(parser().parse_args(cli))
    assert calls[:2] == [
        (Path("kit/contact-delayed"), Path("kit/onset")),
        (Path("kit/trajectory"), Path("kit/ranks")),
    ]
    _, smooth, trajectory = calls[2]
    _, original, triplets = calls[3]
    assert "postOutProb" in smooth and "postOutProb" not in original
    assert original is trajectory["candidate_tracks"]
    pd.testing.assert_frame_equal(original, read_tracks(file), check_exact=True)
    assert trajectory["projection"] == EventProjection(20000, 20200, True)
    assert trajectory["stable_depth_features"] is alternatives
    assert triplets == dict(**KW, tree_device="cpu", blend_velocity=True)
    expected, _ = combine_triplets(
        *proposals(),
        units=UNITS,
        calibration=CAL,
        scene_id=42,
        base_weight=0.2,
        keep_alternatives=alternatives,
    )
    saved = out / "predictions.parquet"
    pd.testing.assert_frame_equal(read_table(saved), expected, check_exact=True)
    record = json.loads((out / "run.json").read_text())
    assert record["method"] == "combined" and record["model_sha256"] == "parents"
    assert record["units"] == vars(UNITS) and record["calibration"] == vars(CAL)
    assert record["input_tracks_sha256"] == sha256(file) and record["predictions_sha256"] == sha256(saved)
    audit = record["audit"]
    assert audit["trajectory"]["model_sha256"] == "trajectory"
    assert audit["trajectory"]["candidate_tracks_sha256"] == sha256(file)
    assert audit["onset"]["weights_sha256"] == "onset-weights"
    assert audit["smoothing"]["tuning"]["selection"] == "auto"
    assert audit["fusion"]["base_weight"] == 0.2 and audit["fusion"]["keep_alternatives"] is alternatives
    files = {"predictions.parquet", "run.json"}
    if not alternatives:
        files.update(("tracks.parquet", "predictions.csv"))
        pd.testing.assert_frame_equal(read_table(out / "tracks.parquet"), original, check_exact=True)
    assert {p.name for p in out.iterdir()} == files
    with pytest.raises(FileExistsError, match="empty"):
        run(parser().parse_args(cli))
    assert len(calls) == 4


def test_reuse_combined_detector_across_recordings_and_reject_invalid_input(tmp_path, calls):
    detector = combined.CombinedDetector("kit")
    table = recording().query("frame < 7")
    before = table.copy()
    with pytest.raises(ValueError, match="at least"):
        detector.predict(table, **KW)
    with pytest.raises(ValueError, match="scene_id"):
        detector.predict(table.assign(scene_id=41), **KW)
    with pytest.raises(ValueError, match="tree device"):
        detector.predict(table, tree_device="other", **KW)
    assert len(calls) == 2
    expected, _ = detector.predict(table, selection="fixed", **KW)
    pd.testing.assert_frame_equal(table, before, check_exact=True)
    file = write_table(table, tmp_path / "short.csv")
    out = tmp_path / "short"
    result = combined.infer_combined(file, detector, out, selection="fixed", **KW)
    assert len(calls) == 6 and result["audit"]["smoothing"]["tuning"]["selection"] == "fixed"
    pd.testing.assert_frame_equal(read_table(out / "predictions.parquet"), expected, check_exact=True)


@pytest.mark.parametrize("model", ["TripletDetector", "TrackDetector"])
def test_combined_requires_both_v6_models(calls, monkeypatch, model):
    monkeypatch.setattr(getattr(combined, model), "config", {"schema": "legacy"})
    with pytest.raises(ValueError, match="v6"):
        combined.CombinedDetector("kit")
    assert len(calls) == 2


def test_combined_rejects_missing_calibration_and_protects_output(tmp_path, calls):
    cmd = ["infer-combined", "--tracks", "input", "--models", "kit", "--output", str(tmp_path)]
    with pytest.raises(SystemExit):
        parser().parse_args(cmd)
    with pytest.raises(ValueError, match="measurement-first-plane"):
        run(parser().parse_args([*cmd, "--event-origin-um", "20200"]))
    existing = tmp_path / "keep"
    existing.write_text("previous")
    with pytest.raises(FileExistsError, match="empty"):
        combined.infer_combined("input", "kit", tmp_path, **KW)
    assert not calls and existing.read_text() == "previous"
