"""Acquisition checks should only need the raw observations."""

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import sha256
from ra3d.tracks import read_tracks
from ra3d.triplets import LAGS, _changes
from ra3d._core.windows import TrackIndex

api = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "inspect_tracks.py"))
inspect_tracks = api["inspect_tracks"]
calibration = DepthCalibration(64900, 74900)
units = Units(5, 40, 500, 2048)


def example():
    big_id = 2**53 + 3
    return pd.DataFrame(
        dict(
            track_id=[big_id, big_id, big_id, big_id + 1, big_id + 1, 1],
            frame=[-1, 0, 4, 0, 1, 3],
            x=[0, 3, 300, 5, 5, 16],
            y=[0, 4, 200, 5, 5, 16],
            z=[1, 1.5, 101, 4, 2, 70],
            diameter_px=[3, 4, 50, 4, 6, 1],
            scene_id=42,
        )
    ).iloc[::-1]


def test_counts_in_physical_units_do_not_bridge_a_gap_or_an_id_change(tmp_path):
    source = tmp_path / "linked.parquet"
    example().to_parquet(source, index=False)
    report = inspect_tracks(source, units, calibration)
    assert report["scene_id"] == 42 and report["sha256"] == sha256(source)
    assert report["observations"] == 6 and report["frames"] == dict(
        first=-1, last=4, populated=5, empty_in_span=1, elapsed_seconds=0.01
    )
    tracks = report["tracks"]
    assert (tracks["count"], tracks["singletons"], tracks["gap_intervals"]) == (3, 1, 1)
    assert tracks["observations_per_track"]["median"] == 2
    m = report["measurements"]
    assert m["diameter_at_least_20_um"] == 4
    assert (m["depth_um"]["min"], m["depth_um"]["max"]) == (-10000, -6000)
    steps = report["adjacent_pairs"]
    assert steps["count"] == 2
    assert steps["absolute_z_step_um"]["median"] == 50
    assert steps["xy_step_um"]["max"] == 25
    assert steps["xy_step_um"]["max_at"] == dict(track_id=2**53 + 3, from_frame=-1)
    assert steps["absolute_diameter_step_um"]["max"] == 10
    assert steps["relative_diameter_step_percent"]["median"] == pytest.approx((200 / 7 + 40) / 2)
    assert report["diameter_by_lag"]["1"] == dict(uninterrupted=2, changes_over_5_um=1)
    moved = inspect_tracks(source, units, DepthCalibration(74900, 74900))
    assert moved["measurements"]["depth_um"]["min"] == 0
    assert moved["adjacent_pairs"] == steps


def test_uninterrupted_lags_agree_with_the_triplet_search(tmp_path):
    source = tmp_path / "sparse.csv.gz"
    rng = np.random.default_rng(189)
    pairs = [(i, j) for i in [2, 3, 400] for j in range(80) if rng.random() > 0.08]
    a = pd.DataFrame(pairs, columns=["track_id", "frame"]).assign(
        x=1, y=2, z=3, diameter_px=rng.integers(1, 7, len(pairs))
    )
    a.sample(frac=1, random_state=154).to_csv(source, index=False)
    result = inspect_tracks(source, units, calibration)
    ix = TrackIndex(read_tracks(source))
    mask = _changes(ix, ix.diameter * units.pixel_pitch_um)
    for bit, lag in enumerate(LAGS):
        report = result["diameter_by_lag"][str(lag)]
        continuous = sum(all((i, t + k) in pairs for k in range(1, lag + 1)) for i, t in pairs)
        assert report["uninterrupted"] == continuous
        assert report["changes_over_5_um"] + len(a) - continuous == int(((mask >> bit) & 1).sum())


def test_sparse_frame_range_and_no_consecutive_steps(tmp_path):
    source = tmp_path / "one.csv"
    limit = np.iinfo(np.int64)
    row = example().iloc[[1, 2]].copy()
    row["frame"] = [limit.max, limit.min]
    row.drop(columns="scene_id").to_csv(source, index=False)
    report = inspect_tracks(source, units, calibration)
    assert report["scene_id"] is None
    assert report["frames"]["empty_in_span"] == 2**64 - 2
    assert report["tracks"]["gap_intervals"] == 1
    assert report["adjacent_pairs"]["count"] == 0
    assert report["adjacent_pairs"]["absolute_z_step_um"] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("error", ["scene", "missing", "other_id", "duplicate", "diameter"])
def test_reject_mixed_recordings_and_invalid_observations(tmp_path, error):
    source = tmp_path / "invalid.csv"
    table = example()
    if error == "duplicate":
        table = pd.concat([table, table])
    elif error == "other_id":
        table["synth_seed"] = 41
    elif error == "diameter":
        table["diameter_px"] = 0
    else:
        table.loc[0, "scene_id"] = 45 if error == "scene" else np.nan
    table.to_csv(source, index=False)
    with pytest.raises(ValueError):
        inspect_tracks(source, units, calibration)


def test_cli_emits_only_json_and_preserves_existing_outputs(tmp_path, capsys):
    source = tmp_path / "one.csv"
    example().iloc[:1].to_csv(source, index=False)
    out = tmp_path / "audit" / "check.json"
    argv = [
        "--tracks",
        str(source),
        "--output",
        str(out),
        "--measurement-first-plane-um",
        "65000",
        "--event-origin-um",
        "70000",
        "--pixel-pitch-um",
        "6",
        "--slice-spacing-um",
        "95",
        "--fps",
        "500",
    ]
    api["main"](argv)
    text = capsys.readouterr().out
    report = json.loads(text)
    assert text == out.read_text() and str(tmp_path) not in text
    assert report["tracks"]["singletons"] == 1 and report["frames"]["elapsed_seconds"] == 0
    assert report["units"]["slice_spacing_um"] == 95
    assert report["calibration"]["event_origin_um"] == 70000
    with pytest.raises(SystemExit):
        api["main"](argv)
    assert text == out.read_text()
    with pytest.raises(SystemExit):
        api["main"](argv[:-1] + ["0"])
    assert "finite and positive" in capsys.readouterr().err
