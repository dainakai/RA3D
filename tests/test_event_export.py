"""Changing the reporting origin must never recompute the scores or move a contact in time."""

import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.config import Units
from ra3d.event_export import export_events
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.physical_tracks import detector_units


def sample(method="combined", *, normalized=False):
    calibration = dict(measurement_first_plane_um=54900.0, event_origin_um=74900.0)
    record = dict(method=method, scene_id=7, rows=2, units=vars(Units(slice_spacing_um=80.0)))
    if normalized:
        info = dict(
            schema="ra3d.normalized-tracks.v1",
            coordinates="indices",
            source_sha256="b" * 64,
            pixel_pitch_um=6.4,
            slice_spacing_um=80.0,
            measurement_first_plane_um=54900.0,
            event_origin_um=74900.0,
            field_width_um=8192.0,
            field_height_um=6144.0,
            depth_min_um=-20000.0,
            depth_max_um=100000.0,
            fps=2000,
        )
        record.update(normalization=info, units=vars(detector_units(info)))
        calibration["measurement_first_plane_um"] = 74900.0
    table = pd.DataFrame(
        dict(
            **calibration,
            projection_spacing_um=record["units"]["slice_spacing_um"],
            scene_id=7,
            candidate_id=["7:T:90:3", "7:1:8:1"],
            candidate_frame=[88, 2],
            review_rank=[1, 2],
            score=[0.8123456789123456, 0.8123456789123456],
            x_um=[354.0, 12.5],
            y_um=[14.5, 6.0],
            z_um=[30200.0, -101.5],
            child_track_id=pd.array([3, None], dtype="Int64"),
            z_um_before_projection=[901.5, 92.0],
            z_um_raw=[2345.5, 222.0],
        )
    )
    if method == "trajectory":
        record["audit"] = {"projection": calibration}
        table = table.rename(columns={"scene_id": "synth_seed"})
    else:
        record["calibration"] = calibration
    return record, table


def save(root, record, table):
    record["predictions_sha256"] = sha256(write_table(table, root / "predictions.parquet"))
    write_json(record, root / "run.json")
    return root


@pytest.mark.parametrize("method", ["trajectory", "triplets", "combined"])
@pytest.mark.parametrize("normalized", [True, False])
def test_report_from_calibrated_run(tmp_path, method, normalized):
    record, original = sample(method, normalized=normalized)
    root = save(tmp_path / "source", record, original)
    before = {p: sha256(p) for p in root.iterdir()}
    out = tmp_path / "report"
    report = run(
        parser().parse_args(
            ["export-events", "--run", str(root), "--event-origin-um", "93736.5", "--output", str(out)]
        )
    )
    assert report == json.loads((out / "export.json").read_text())
    assert report["run_sha256"] == before[root / "run.json"]
    assert report["predictions_sha256"] == before[root / "predictions.parquet"]
    assert report["depth_shift_um"] == -18836.5
    assert report["fps"] == (2000 if normalized else 4000)
    for ext in ("csv", "parquet"):
        path = out / f"events.{ext}"
        assert sha256(path) == report[f"events_{ext}_sha256"]
        events = read_table(path)
        assert events.event_origin_um.eq(93736.5).all() and events.scene_id.eq(7).all()
        assert events.source_event_origin_um.eq(74900.0).all()
        assert events.z_um.tolist() == [11363.5, -18938.0]
        assert events.source_z_um.equals(original.z_um)
        assert "z_um_raw" not in events and "z_um_before_projection" not in events
        for name in ("candidate_id", "candidate_frame", "score", "review_rank", "x_um", "y_um"):
            assert events[name].equals(original[name])
        assert events.child_track_id.iloc[0] == 3 and pd.isna(events.child_track_id.iloc[1])
    assert {p: sha256(p) for p in root.iterdir()} == before
    with pytest.raises(FileExistsError):
        export_events(root, out, event_origin_um=0)
    with pytest.raises(FileNotFoundError):
        export_events(out, tmp_path / "second", event_origin_um=10)


def test_empty_trajectory_run(tmp_path):
    record, table = sample("trajectory")
    record["rows"] = 0
    root = save(tmp_path / "source", record, table.iloc[:0].drop(columns="synth_seed"))
    report = export_events(root, tmp_path / "out", event_origin_um=0)
    assert report["rows"] == 0 and report["depth_shift_um"] == 74900
    result = read_table(tmp_path / "out/events.csv")
    assert result.empty and {"scene_id", "source_z_um", "z_um"} <= set(result)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("event_origin_um", 74899, "event_origin_um"),
        ("measurement_first_plane_um", None, "measurement_first_plane_um"),
        ("projection_spacing_um", 100, "projection_spacing_um"),
        ("scene_id", 8, "same scene"),
        ("candidate_id", "7:T:90:3", "duplicate"),
        ("score", 1.1, "scores"),
        ("review_rank", 1, "review rank"),
        ("z_um", np.inf, "nonfinite"),
    ],
)
def test_reject_mixed_or_invalid_proposals(tmp_path, field, value, error):
    record, table = sample()
    table.loc[1, field] = value
    root = save(tmp_path / "source", record, table)
    with pytest.raises(ValueError, match=error):
        export_events(root, tmp_path / "out", event_origin_um=0)
    assert not (tmp_path / "out").exists()


def test_reject_missing_or_inconsistent_origin_and_changed_file(tmp_path):
    record, table = sample("trajectory", normalized=True)
    root = save(tmp_path / "source", record, table)
    out = tmp_path / "out"
    for bad, error in [
        ({"audit": {}}, "calibrated"),
        ({"method": "paper"}, "Expected"),
        ({"rows": 1}, "count"),
        ({"predictions_sha256": "a" * 64}, "checksum"),
        (
            {"audit": {"projection": dict(measurement_first_plane_um=54900, event_origin_um=74900)}},
            "normalized depth origin",
        ),
    ]:
        write_json({**record, **bad}, root / "run.json")
        with pytest.raises(ValueError, match=error):
            export_events(root, out, event_origin_um=0)
    write_json(record, root / "run.json")
    with pytest.raises(ValueError, match="event_origin_um"):
        export_events(root, out, event_origin_um=float("nan"))
    table["z_um"] = 1.7e308
    save(root, record, table)
    with pytest.raises(ValueError, match="nonfinite"):
        export_events(root, out, event_origin_um=-1.7e308)
    assert not out.exists()
