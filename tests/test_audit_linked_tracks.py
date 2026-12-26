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
