"""Moving a RA3D link directory must not change calibration or activate event projection."""

import json

import pytest

from ra3d.cli import parser, run
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.io import sha256
from ra3d.tracks import linked_input


def make_run(path, **updates):
    path.mkdir()
    raw = path / "trajectory3d.parquet"
    raw.write_bytes(b"raw observations")
    record = dict(
        source="/no/longer/mounted",
        trajectory_sha256=sha256(raw),
        pixel_pitch_um=4.5,
        slice_spacing_um=50,
        measurement_first_plane_um=20000,
    )
    record.update(updates)
    (path / "ra3d_link.json").write_text(json.dumps(record))
    return path


def triplets(*args):
    return parser().parse_args(
        ["infer-triplets", "--model", "model", "--output", "out", "--event-origin-um", "20200", *args]
    )


def trajectory(*args):
    return parser().parse_args(
        ["infer-tracks", "--tracks", "smoothed", "--model", "model", "--output", "out", *args]
    )


def capture(tracks, model, output, **kwargs):
    return tracks, kwargs


def test_relocated_triplets_use_distinct_measurement_plane_and_event_origin(tmp_path, monkeypatch):
    monkeypatch.setattr("ra3d.triplet_model.infer_triplets", capture)
    new = make_run(tmp_path / "old").rename(tmp_path / "new")
    args = triplets(
        "--link-run", str(new), "--pixel-pitch-um", "4.5", "--fps", "2000", "--image-size-px", "512"
    )
    raw, values = run(args)
    assert args.tracks is None and args.measurement_first_plane_um is None
    assert raw == new / "trajectory3d.parquet"
    assert values["units"] == Units(4.5, 50, 2000, 512)
    assert values["calibration"] == DepthCalibration(20000, 20200)
    assert values["calibration"].offset_um(values["units"]) == -250


def test_trajectory_reads_raw_and_keeps_projection_optional(tmp_path, monkeypatch):
    monkeypatch.setattr("ra3d.track_model.infer_tracks", capture)
    folder = make_run(tmp_path / "linked")
    args = ["--link-run", str(folder)]
    smooth, result = run(trajectory(*args))
    assert smooth == "smoothed" and result["candidate_tracks"] == folder / "trajectory3d.parquet"
    assert result["units"] == Units(4.5, 50) and result["projection"] is None
    _, result = run(trajectory(*args, "--event-origin-um", "0", "--blend-xy"))
    assert result["projection"] == EventProjection(20000, 0, True)
    with pytest.raises(ValueError, match="together"):
        run(trajectory(*args, "--blend-xy"))


def test_legacy_link_requires_explicit_plane_for_projection(tmp_path, monkeypatch):
    monkeypatch.setattr("ra3d.triplet_model.infer_triplets", capture)
    folder = make_run(tmp_path / "old")
    receipt = folder / "ra3d_link.json"
    record = json.loads(receipt.read_text())
    del record["measurement_first_plane_um"]
    receipt.write_text(json.dumps(record))
    args = ["--link-run", str(folder)]
    with pytest.raises(ValueError, match="measurement-first-plane"):
        run(triplets(*args))
    with pytest.raises(ValueError, match="measurement-first-plane"):
        run(trajectory(*args, "--event-origin-um", "20200"))
    _, values = run(triplets(*args, "--measurement-first-plane-um", "19800"))
    assert values["calibration"] == DepthCalibration(19800, 20200)


@pytest.mark.parametrize("option", ["--pixel-pitch-um", "--slice-spacing-um", "--measurement-first-plane-um"])
def test_reject_inconsistent_overrides_before_scoring(tmp_path, option):
    with pytest.raises(ValueError, match=option + " conflicts"):
        run(triplets("--link-run", str(make_run(tmp_path / "linked")), option, "10"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("trajectory_sha256", None),
        ("pixel_pitch_um", False),
        ("pixel_pitch_um", -5),
        ("slice_spacing_um", 0),
        ("slice_spacing_um", "100"),
        ("measurement_first_plane_um", 10**400),
        ("measurement_first_plane_um", float("inf")),
        ("measurement_first_plane_um", None),
    ],
)
def test_reject_unusable_link_metadata(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        linked_input(make_run(tmp_path / "linked", **{field: value}))


def test_mismatched_table_or_missing_receipt(tmp_path):
    folder = make_run(tmp_path / "linked")
    (folder / "trajectory3d.parquet").write_bytes(b"other recording")
    with pytest.raises(ValueError, match="checksum"):
        run(trajectory("--link-run", str(folder)))
    with pytest.raises(ValueError, match="both"):
        linked_input(tmp_path)


def test_manual_units_and_exclusive_inputs(monkeypatch):
    monkeypatch.setattr("ra3d.triplet_model.infer_triplets", capture)
    with pytest.raises(ValueError, match="measurement-first-plane"):
        run(triplets("--tracks", "raw"))
    manual = ["--tracks", "raw", "--measurement-first-plane-um", "0"]
    raw, result = run(triplets(*manual))
    assert raw == "raw" and result["units"] == Units()
    with pytest.raises(ValueError, match="positive"):
        run(triplets(*manual, "--pixel-pitch-um", "0"))
    with pytest.raises(SystemExit):
        triplets(*manual, "--link-run", "linked")
    with pytest.raises(SystemExit):
        trajectory("--candidate-tracks", "raw", "--link-run", "linked")
    with pytest.raises(SystemExit):
        parser().parse_args(["infer-triplets", "--model", "a", "--output", "b", "--link-run", "linked"])
