"""Identity agreement is an audit on assigned locations, never an input to the assignment."""

from pathlib import Path
import runpy

import pandas as pd
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/audit_triplet_identities.py"))
audit, counts = api["audit_scene"], api["counts"]


def data():
    events = pd.DataFrame(
        dict(
            scene_id=10,
            method="triplets",
            candidate_id=["near", "far", "other"],
            score=[0.8, 0.9, 0.4],
            parent_frame=7,
            candidate_frame=10,
            small_parent_track_id=[1, 1, 3],
            large_parent_track_id=2,
            child_track_id=[1, 3, 4],
            x_um=[2.0, 4.0, 575.0],
            y_um=0.0,
            z_um=[0.0, 900.0, 0.0],
        )
    )
    truth = pd.DataFrame(
        dict(
            collision_event_id=[22, 23],
            frame=[10, 9],
            child_id=[100, 101],
            parent1_id=20,
            parent2_id=[10, 30],
            x_um=[0.0, 600.0],
            y_um=0.0,
            z_um=0.0,
        )
    )
    mapping = pd.DataFrame(
        dict(
            frame=[7, 7, 7, 10, 10],
            observed_track_id=[1, 2, 3, 1, 3],
            source_particle_id=[10, 20, 30, 100, 10],
        )
    )
    return events, truth, mapping


def test_location_first_reversed_parent_order_and_frame_dependent_ids():
    rows = audit(10, *data(), 0.4)
    assert rows.candidate_id.tolist() == ["far", "near", "other"]
    assert rows.projected_identity.tolist() == ["wrong_child", "unmatched", "missing_mapping"]
    assert rows.strict_identity.tolist() == ["unmatched", "verified", "missing_mapping"]
    assert rows.new_child_track.tolist() == [True, False, True]
    assert rows.child_maps_to_parent.tolist() == [True, False, False]
    assert pd.isna(rows.projected_event_id[1])
    result = counts(rows)
    assert result["strict"]["unmatched_child_maps_to_parent"] == 1
    assert result["projected"]["matched"] == 2
    assert result["projected"]["exact_frame"] == 1


def test_empty_mapping_and_empty_threshold_selection():
    events, truth, mapping = data()
    rows = audit(10, events, truth, mapping.iloc[:0], 0.8)
    assert counts(rows)["projected"]["missing_mapping"] == 1
    assert counts(rows)["strict"]["verified"] == 0
    assert counts(audit(10, events, truth, mapping, 1.0))["projected"]["matched"] == 0
    assert counts(audit(10, events, truth.iloc[:0], mapping, 0.4))["strict"]["unmatched"] == 3


def test_identity_audit_rejects_fused_or_ambiguous_inputs():
    events, truth, mapping = data()
    with pytest.raises(ValueError, match="standalone"):
        audit(10, events.assign(triplet_action="added"), truth, mapping, 0.5)
    with pytest.raises(ValueError, match="duplicate"):
        audit(10, events, truth, pd.concat([mapping, mapping]), 0.5)
    with pytest.raises(ValueError, match="scene_id"):
        audit(11, events, truth, mapping, 0.5)
    with pytest.raises(ValueError, match="precede"):
        audit(10, events.assign(parent_frame=10), truth, mapping, 0.5)


def test_corrected_contact_looks_up_the_child_at_its_actual_observation():
    events, truth, mapping = data()
    events = events.iloc[:1].assign(child_frame=10, candidate_frame=9)
    row = audit(10, events, truth, mapping, 0.5).iloc[0]
    assert row.child_frame == 10 and row.candidate_frame == 9
    assert row.strict_identity == "verified" and row.strict_frame_error == -1
    with pytest.raises(ValueError, match="precede"):
        audit(10, events.assign(child_frame=7), truth, mapping, 0.5)
