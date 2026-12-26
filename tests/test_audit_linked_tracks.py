"""One-recording tracking audit with independent measurement and truth origins."""

import json
from pathlib import Path
import runpy

import pandas as pd
import pytest


@pytest.fixture
def audit(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.chdir(tmp_path)
    main = runpy.run_path(str(examples / "audit_linked_tracks.py"))["main"]
    pd.DataFrame(
        dict(
            scene_id=42,
            particle_id=[7, 8, 7, 8, 7, 8, 9],
            frame=[4, 4, 5, 5, 6, 6, 6],
            center_in_volume=[1, 1, 1, 1, 1, 1, 0],
            x_px=[0, 20, 0, 20, 0, 20, 50],
            y_px=2,
            z_um=20,
            diameter_um=10,
        )
    ).to_csv("truth.csv", index=False)
    pd.DataFrame(
        dict(
            synth_seed=42,
            frame=[4, 4, 5, 5, 6, 6],
            track_id=[1, 2, 3, 2, 3, 9],
            x=[0, 20, 0, 20, 0, 50],
            y=2,
            z=2.5,
            diameter_px=1.1,
        )
    ).to_parquet("raw.parquet", index=False)

    def run(*args):
        main(
            [
                "--scene-id",
                "42",
                "--frames",
                "3",
                "--first-frame",
                "4",
                "--measurement-first-plane-um",
                "640",
                "--volume-front-um",
                "770",
                "--pixel-pitch-um",
                "10",
                "--slice-spacing-um",
                "100",
                "--particles",
                "truth.csv",
                "--tracks",
                "raw.parquet",
                "--output",
                "report",
                *args,
            ]
        )

    return run


def compare_runs(*args):
    from compare_tracking_audits import main

    main(
        [
            "--particles",
            "truth.csv",
            "--reference",
            "report",
            "raw.parquet",
            "--other",
            "second",
            "other.parquet",
            "--lag",
            "1",
            "--output",
            "paired.json",
            *args,
        ]
    )


def test_same_motion_with_two_different_optical_grids(audit):
    truth = pd.read_csv("truth.csv")
    truth.assign(x_um=truth.x_px * 10, y_um=truth.y_px * 10).to_csv("truth.csv", index=False)
    audit("--truth-xy-um", "--xy-gate-um", "80")
    tracks = pd.read_parquet("raw.parquet")
    tracks.loc[5, "x"] = 20
    large = 2**53
    tracks.assign(
        track_id=[large, 2, large, 2, large + 1, 2],
        x=(tracks.x * 10 + 4) / 12.8,
        y=tracks.y * 10 / 12.8,
        z=1.25,
        diameter_px=10 / 12.8,
    ).to_parquet("other.parquet", index=False)
    audit(
        "--tracks",
        "other.parquet",
        "--output",
        "second",
        "--truth-xy-um",
        "--xy-gate-um",
        "80",
        "--pixel-pitch-um",
        "12.8",
        "--slice-spacing-um",
        "200",
        "--volume-front-um",
        "1070",
        "--measurement-first-plane-um",
        "1040",
    )
    compare_runs()
    result = json.loads(Path("paired.json").read_text())
    assert result["coverage"]["both"] == 5 and result["coverage"]["gained"] == 1
    assert result["all_pairs"] == dict(eligible=4, reference=2, other=3, both=1, gained=2, lost=1)
    assert result["common_pairs"] == dict(eligible=3, reference=2, other=2, both=1, gained=1, lost=1)
    errors = result["common_errors"]
    assert errors["xy_um"]["other"]["mae"] == pytest.approx(4)
    assert errors["depth_um"]["other"]["mae"] == 0
    assert errors["diameter_um"]["reference"]["mae"] == pytest.approx(1)
    assert errors["diameter_um"]["other"]["mae"] == pytest.approx(0)
    with pytest.raises(FileExistsError):
        compare_runs()
    compare_runs("--lag", "100", "--output", "long.json")
    assert json.loads(Path("long.json").read_text())["common_pairs"]["eligible"] == 0
    with pytest.raises(ValueError, match="audited table"):
        compare_runs("--other", "second", "raw.parquet", "--output", "bad.json")
    Path("second/mapping.parquet").write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="mapping changed"):
        compare_runs("--output", "bad.json")


def test_disjoint_assignments_do_not_imply_perfect_localization(audit):
    truth = pd.read_csv("truth.csv")
    truth.assign(x_um=truth.x_px * 10, y_um=truth.y_px * 10).to_csv("truth.csv", index=False)
    audit("--truth-xy-um")
    pd.read_parquet("raw.parquet").assign(x=400).to_parquet("other.parquet", index=False)
    options = ["--output", "second", "--tracks", "other.parquet", "--truth-xy-um"]
    audit(*options)
    compare_runs()
    result = json.loads(Path("paired.json").read_text())
    assert result["coverage"]["both"] == result["common_pairs"]["eligible"] == 0
    assert result["common_errors"]["depth_um"]["other"] == {"n": 0}
    audit(*options, "--output", "narrow", "--xy-gate-um", "40")
    with pytest.raises(ValueError, match="physical XY gate"):
        compare_runs("--other", "narrow", "other.parquet", "--output", "bad.json")
    truth.to_csv("truth.csv", index=False)
    with pytest.raises(ValueError, match="supplied particle truth"):
        compare_runs("--output", "bad.json")


def test_pixel_truth_must_be_reaudited_in_micrometres(audit):
    audit()
    with pytest.raises(ValueError, match="truth-xy-um"):
        compare_runs()


def test_optical_depth_and_identity_recall(audit):
    audit("--particles-per-frame", "2")
    result = json.loads(Path("report/tracking.json").read_text())
    assert result["matched"] == 5 and result["truth_observations"] == result["detections"] == 6
    assert result["all_matched"]["depth_um"]["mae"] == 0
    assert result["all_matched"]["diameter_um"]["mae"] == pytest.approx(1)
    pairs = result["endpoint_pairs"]["1"]
    assert pairs["recall"] == 2 / 4 and pairs["association_recall"] == 2 / 3
    assert result["endpoint_pairs"]["100"]["recall"] is None
    mapped = pd.read_parquet("report/mapping.parquet")
    assert len(mapped) == 5 and set(mapped.source_particle_id) == {7, 8}
    assert set(mapped.observed_track_id) == {1, 2, 3}
    with pytest.raises(FileExistsError):
        audit()


def test_empty_xy_assignment_keeps_denominators(audit):
    pd.read_csv("truth.csv").assign(y_px=50).to_csv("truth.csv", index=False)
    audit()
    stats = json.loads(Path("report/tracking.json").read_text())
    assert stats["matched"] == stats["coverage"] == 0
    assert stats["all_matched"]["depth_um"] == {"n": 0}
    assert stats["endpoint_pairs"]["1"]["association_recall"] is None
    assert pd.read_parquet("report/mapping.parquet").empty


@pytest.mark.parametrize(
    "flag,value",
    [("--scene-id", "43"), ("--frames", "2"), ("--xy-gate-px", "nan"), ("--particles-per-frame", "1")],
)
def test_mismatched_inputs(audit, flag, value):
    with pytest.raises(ValueError):
        audit(flag, value)
    assert not Path("report").exists()


def test_duplicate_truth_and_missing_scene(audit):
    truth = pd.read_csv("truth.csv")
    pd.concat([truth, truth.iloc[:1]]).to_csv("truth.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        audit()
    truth.to_csv("truth.csv", index=False)
    tracks = pd.read_parquet("raw.parquet")
    tracks.loc[0, "synth_seed"] = None
    tracks.to_parquet("raw.parquet", index=False)
    with pytest.raises(ValueError, match="scene"):
        audit()


@pytest.mark.parametrize("pitch", [5.0, 12.8, 20.0])
def test_calibrated_audit_ignores_old_pixel_columns_at_fixed_physical_gate(audit, pitch):
    from ra3d.io import sha256, write_json

    truth = pd.read_csv("truth.csv")
    truth.assign(x_um=truth.x_px * 10, y_um=truth.y_px * 10, x_px=900, y_px=1000).rename(
        columns={"particle_id": "track_id"}
    ).to_csv("truth.csv", index=False)
    sensor = pd.read_parquet("raw.parquet")
    sensor["x"] = (sensor.x * 10 + 79) / pitch
    sensor["y"] = sensor.y * 10 / pitch
    sensor["diameter_px"] = 11 / pitch
    sensor.loc[1, "x"] = (200 + 81) / pitch
    base = Path("link")
    base.mkdir()
    track = base / "trajectory3d.parquet"
    sensor.to_parquet(track, index=False)
    write_json(
        dict(
            pixel_pitch_um=pitch,
            slice_spacing_um=100,
            measurement_first_plane_um=640,
            trajectory_sha256=sha256(track),
            association_unit_um=10,
            measurement_grid={"wavelength_um": 0.532},
        ),
        base / "ra3d_link.json",
    )
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/audit_linked_tracks.py"))[
        "main"
    ]
    command = [
        "--link-run",
        str(base),
        "--scene-id",
        "42",
        "--frames",
        "3",
        "--first-frame",
        "4",
        "--volume-front-um",
        "770",
        "--particles",
        "truth.csv",
        "--truth-id",
        "track_id",
        "--truth-xy-um",
        "--xy-gate-um",
        "80",
        "--output",
        "report",
    ]
    with pytest.raises(ValueError, match="conflicts"):
        main([*command, "--pixel-pitch-um", "1"])
    main(command)
    result = json.loads(Path("report/tracking.json").read_text())
    assert result["xy_gate_um"] == 80 and result["xy_gate_px"] == 80 / pitch
    assert result["truth_xy"] == "micrometres" and result["truth_id"] == "track_id"
    assert result["association_unit_um"] == 10 and result["measurement_grid"] == {"wavelength_um": 0.532}
    assert result["matched"] == 4 and result["truth_observations"] == 6
    assert result["all_matched"]["depth_um"]["mae"] == 0
    assert result["all_matched"]["diameter_um"]["mae"] == pytest.approx(1)


def test_physical_assignment_requires_opt_in_columns_and_valid_gate(audit):
    with pytest.raises(ValueError, match="x_um"):
        audit("--truth-xy-um")
    with pytest.raises(ValueError, match="gate"):
        audit("--xy-gate-um", "0")
    with pytest.raises(SystemExit):
        audit("--xy-gate-px", "8", "--xy-gate-um", "80")
