"""Localization diagnostics must compare the same physical proposals on both sides."""

from pathlib import Path
import runpy

import pandas as pd
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/audit_contact_timing.py"))
paired_errors = api["paired_errors"]
summarize = api["summarize"]


def sample():
    table = pd.DataFrame(
        dict(
            candidate_id=["early", "best", "outside"],
            survivor_track_id=[20, 20, 20],
            vanished_track_id=[10, 10, 10],
            candidate_frame_raw=[17, 19, 35],
            candidate_frame=[20, 18, 21],
            proposal_score=[0.7, 0.8, 0.99],
            score=[0.99, 0.6, 0.8],
            synth_seed=23,
            x_um_raw=100.0,
            y_um_raw=120.0,
            z_um_raw=300.0,
            x_um=103.0,
            y_um=124.0,
            z_um=306.0,
        )
    )
    truth = pd.DataFrame(
        [
            dict(
                collision_event_id=1,
                frame=20,
                parent1_id=5,
                parent2_id=4,
                child_id=6,
                x_um=100.0,
                y_um=120.0,
                z_um=300.0,
            )
        ]
    )
    mapping = pd.DataFrame(
        [(10, 8, 4), (10, 19, 4), (20, 8, 5), (20, 19, 5), (20, 20, 6), (20, 31, 6)],
        columns=["observed_track_id", "frame", "source_particle_id"],
    )
    return table, truth, mapping


def test_pairing_uses_parent_roles_and_child_support_before_final_scores():
    reference, truth, mapping = sample()
    alternative = reference.iloc[::-1].assign(candidate_frame=20, x_um=100.0, score=0.0)
    rows = paired_errors(reference, alternative, truth, mapping)
    assert rows.candidate_id.tolist() == ["best"]
    report = summarize(rows, len(truth))
    assert report["paired_events"] == 1
    assert report["frames"]["smaller"] == 1
    assert report["frames"]["alternative"]["exact"] == 1
    assert report["xy_um"]["reference"]["mean"] == 5
    assert report["xy_um"]["alternative"]["mean"] == 4
    assert report["z_um"]["same"] == 1


def test_reject_unpaired_runs_mixed_scenes_and_identity_gaps():
    table, truth, mapping = sample()
    with pytest.raises(ValueError, match="original proposals"):
        paired_errors(table, table.assign(x_um_raw=75), truth, mapping)
    with pytest.raises(ValueError, match="one scene"):
        paired_errors(table, table.assign(synth_seed=24), truth, mapping)
    for missing in [mapping.iloc[1:], mapping.iloc[:-1], mapping.assign(frame=[7, 19, 8, 19, 20, 31])]:
        with pytest.raises(ValueError, match="identity support"):
            paired_errors(table, table, truth, missing)
    with pytest.raises(ValueError, match="duplicate"):
        paired_errors(table, table, truth, pd.concat([mapping, mapping.iloc[:1]]))
