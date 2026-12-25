"""Check the independent visibility, size and split-track cues on known motion."""

import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import main
from ra3d.config import Units
from ra3d.contact_evidence import contact_evidence, inspect_contacts
from ra3d.io import sha256, write_json, write_table

BIG = 2**54 + 3


def example():
    rows = []
    # Two 15 µm drops at symmetric positions and velocities. One 18.9 µm child.
    for track, frames, x, velocity, d in [
        (BIG, range(0, 30), 99.0, 0.5, 3.0),
        (20, range(0, 30), 101.0, -0.5, 3.0),
        (30, range(31, 60), 100.0, 0.0, np.cbrt(54.0)),
    ]:
        for f in frames:
            rows.append((track, f, x + velocity * (f - 30), 80.0, 6.0, d))
    table = pd.DataFrame(rows, columns=["track_id", "frame", "x", "y", "z", "diameter_px"])
    events = pd.DataFrame(
        dict(
            candidate_id=["x"],
            candidate_frame=[30],
            small_parent_track_id=[BIG],
            large_parent_track_id=[20],
            child_track_id=[30],
            score=[0.8],
            scene_id=[42],
        )
    )
    return table, events


def test_center_conservation_and_true_gaps():
    tracks, events = example()
    frame = contact_evidence(tracks, events, method="triplets", units=Units(pixel_pitch_um=5.0))
    r = frame.iloc[0]
    assert r.a_track_id == BIG and r.a_diameter_um == 15.0
    assert r.both_visible_frames == 14 and r.either_visible_frames == 14 and r.alternating_frames == 0
    assert r.parent_separation_xy_um == pytest.approx(10.0)
    assert r.diameter_residual_um == pytest.approx(0.0, abs=1.0e-12)
    assert r.center_error_xy_um == pytest.approx(0.0, abs=1.0e-12)
    assert r.velocity_error_xy_um_per_frame == pytest.approx(0.0, abs=1.0e-12)
    assert r.a_observations == r.b_observations == r.c_observations == 26
    assert pd.isna(r.a_alternate_id) and pd.isna(r.b_alternate_distance)
    gapped = tracks[(tracks.track_id == 30) | ((tracks.frame % 2 == 1) == (tracks.track_id == 20))]
    r = contact_evidence(gapped, events, method="triplets").iloc[0]
    assert r.both_visible_frames == 0 and r.either_visible_frames == 14 and r.alternating_frames == 13


def test_best_continuation_uses_velocity_and_excludes_all_participants():
    tracks, events = example()
    rows = []
    for track, frames, v in [
        (1, [42, 43, 44], 2.0),
        (2, [42, 43, 52], 0.5),
        (3, [71, 72, 73], 0.5),
        (BIG + 1, [42, 47, 51], 0.5),
    ]:
        for f in frames:
            rows.append((track, f, 105.0 + (f - 42) * v, 80.0, 6.0, 3.0))
    raw = pd.concat([pd.DataFrame(rows, columns=tracks.columns), tracks])
    r = contact_evidence(raw, events, method="triplets")
    assert r.a_alternate_id.dtype == "Int64" and r.a_alternate_id[0] == BIG + 1
    assert r.a_alternate_lag_frames[0] == 12
    assert r.a_alternate_distance[0] == pytest.approx(0.0, abs=1.0e-10)
    assert r.b_alternate_id[0] in [BIG + 1, 1]


def test_mixed_and_empty_and_one_point_fits():
    tracks, events = example()
    both = pd.concat([events, events.assign(candidate_id="y")], ignore_index=True)
    tri = ["small_parent_track_id", "large_parent_track_id", "child_track_id"]
    both[tri] = both[tri].astype("Int64")
    both.loc[1, tri] = pd.NA
    both["vanished_track_id"] = pd.array([pd.NA, BIG], dtype="Int64")
    both["survivor_track_id"] = pd.array([pd.NA, 20], dtype="Int64")
    r = contact_evidence(tracks, both, method="combined")
    assert r.source.tolist() == ["triplet", "trajectory"] and r.c_track_id.tolist() == [30, 20]
    assert r.a_track_id.tolist() == [BIG, BIG]
    assert np.isnan(r.diameter_residual_um[1]) and r.c_observations[1] == 0
    empty = contact_evidence(tracks, both.iloc[:0], method="combined")
    assert not len(empty) and empty.columns.tolist() == r.columns.tolist()
    one = contact_evidence(tracks.groupby("track_id").tail(1), both, method="combined")
    assert one.parent_separation_xy_um.isna().all() and one.a_alternate_id.isna().all()
    both.loc[1, "child_track_id"] = 30
    with pytest.raises(ValueError, match="together"):
        contact_evidence(tracks, both, method="combined")


@pytest.mark.parametrize(
    "values,error",
    [
        (dict(candidate_frame=30.5), "integers"),
        (dict(score=np.nan), "nonfinite"),
        (dict(small_parent_track_id=20), "distinct"),
        (dict(large_parent_track_id=12), "missing trajectory"),
    ],
)
def test_reject_invalid_roles(values, error):
    tracks, events = example()
    with pytest.raises(ValueError, match=error):
        contact_evidence(tracks, events.assign(**values), method="triplets")


def test_inspection_preserves_input_and_checks_provenance(tmp_path):
    tracks, events = example()
    run = tmp_path / "run"
    raw = write_table(tracks, tmp_path / "raw.parquet")
    p = write_table(events, run / "predictions.parquet")
    output = tmp_path / "out"
    record = dict(
        units=vars(Units()),
        method="triplets",
        rows=1,
        scene_id=42,
        input_tracks_sha256=sha256(raw),
        predictions_sha256=sha256(p),
    )
    write_json(record, run / "run.json")
    assert (
        main(
            [
                "inspect-contacts",
                "--run",
                str(run),
                "--tracks",
                str(raw),
                "--output",
                str(output),
                "--min-score",
                ".8",
            ]
        )
        == 0
    )
    assert sha256(p) == record["predictions_sha256"]
    report = json.loads((output / "inspection.json").read_text())
    assert report["rows"] == 1 and report["verified_predictions"]
    assert pd.read_parquet(output / "contacts.parquet").a_track_id[0] == BIG
    assert pd.read_csv(output / "contacts.csv").candidate_id[0] == "x"
    with pytest.raises(FileExistsError):
        inspect_contacts(run, raw, output)
    assert inspect_contacts(run, raw, tmp_path / "empty", min_score=0.9)["rows"] == 0
    with pytest.raises(ValueError, match="same raw"):
        inspect_contacts(run, p, tmp_path / "wrong")
    with pytest.raises(ValueError, match="min_score"):
        inspect_contacts(run, raw, tmp_path / "bad", min_score=np.nan)
    write_json(dict(record, scene_id=43), run / "run.json")
    with pytest.raises(ValueError, match="one scene"):
        inspect_contacts(run, raw, tmp_path / "wrong")
    write_table(events.assign(score=0.5), p)
    with pytest.raises(ValueError, match="checksum"):
        inspect_contacts(run, raw, tmp_path / "wrong")
