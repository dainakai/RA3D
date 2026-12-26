"""Identity agreement is an audit on assigned locations, never an input to the assignment."""

from pathlib import Path
import runpy

import pandas as pd
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/audit_triplet_identities.py"))
audit, counts = api["audit_scene"], api["counts"]
identity_budget = api["identity_budget"]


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


def test_later_observation_changes_identity_and_keeps_assignment():
    events, truth, mapping = data()
    events = events.iloc[:1].assign(
        child_frame=10,
        identity_score=0.3,
        suggested_child_frame=11,
        suggested_parent_frame=8,
        suggested_small_parent_track_id=1,
        suggested_large_parent_track_id=2,
        suggested_child_track_id=9,
        suggested_identity_score=0.7,
    )
    mapping.loc[mapping.frame.eq(10), "source_particle_id"] = 4
    mapping = pd.concat(
        [
            mapping,
            pd.DataFrame(
                dict(
                    frame=[8, 8, 11],
                    observed_track_id=[1, 2, 9],
                    source_particle_id=[10, 20, 100],
                )
            ),
        ],
        ignore_index=True,
    )
    before = audit(10, events, truth, mapping, 0.5)
    after = api["check_suggestions"](10, events, truth, mapping, 0.5, before)
    assert before.strict_identity.tolist() == ["wrong_child"]
    assert after.strict_identity.tolist() == ["verified"]
    assert before.candidate_frame.equals(after.candidate_frame)
    assert before.strict_event_id.equals(after.strict_event_id)
    assert after.child_frame.tolist() == [11]
    report = api["suggestion_counts"](before, after)
    assert report["changed"] == 1 and report["strict"] == dict(gained=1, lost=0)


def test_quality_shortlist_keeps_original_assignments_and_checks_rematching():
    events, truth, mapping = data()
    events["identity_score"] = [0.95, 0.1, 0.4]
    rows = audit(10, events, truth, mapping, 0.4)
    original = rows.copy()
    report = identity_budget(rows, {10: truth}, 1)
    assert report["available"] == 3 and report["shared_reviews"] == 0
    assert report["score"]["threshold"] == 0.9
    assert report["score"]["fixed"]["projected"]["wrong_child"] == 1
    chosen = report["identity_score"]
    assert chosen["threshold"] == 0.95
    assert chosen["fixed"]["projected"]["unmatched"] == 1
    assert chosen["rematched"]["projected"]["verified"] == 1
    assert chosen["fixed"]["strict"]["verified"] == 1
    assert identity_budget(rows, {10: truth}, 10)["identity_score"]["rematched"] == counts(rows)
    pd.testing.assert_frame_equal(rows, original)


def test_identity_budget_pools_scenes_without_splitting_ties_or_matching_across_scenes():
    events, truth, mapping = data()
    events["identity_score"] = [0.95, 0.1, 0.4]
    rows = pd.concat(
        [
            audit(10, events, truth, mapping, 0.4),
            audit(11, events.assign(scene_id=11), truth.iloc[:0], mapping, 0.4),
        ],
        ignore_index=True,
    )
    labels = {10: truth, 11: truth.iloc[:0]}
    for limit in (0, 1):
        first = identity_budget(rows, labels, limit)["identity_score"]
        assert first["unused"] == limit and first["threshold"] is None and first["next_group_size"] == 2
        assert first["rematched"]["reviews"] == first["fixed"]["reviews"] == 0
    top = identity_budget(rows, labels, 3)["identity_score"]
    assert top["unused"] == 1 and top["next_group_size"] == 2
    assert top["rematched"]["projected"]["verified"] == 1
    assert top["rematched"]["projected"]["unmatched"] == 1
    assert identity_budget(rows.iloc[:0], labels, 4)["score"]["unused"] == 4
    for value in (-1, False, 0.1):
        with pytest.raises(ValueError, match="budget"):
            identity_budget(rows, labels, value)
    with pytest.raises(ValueError, match="identity_score"):
        identity_budget(rows.drop(columns="identity_score"), labels, 2)
    with pytest.raises(ValueError, match="identity score"):
        audit(10, events.assign(identity_score=1.2), truth, mapping, 0.4)
