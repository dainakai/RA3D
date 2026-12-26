"""Checks for the distinction between a measurement effect and a training effect."""

from pathlib import Path
import runpy

import pandas as pd
import pytest


@pytest.fixture()
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    return (
        runpy.run_path(str(root / "prepare_triplet_inputs.py")),
        runpy.run_path(str(root / "compare_triplet_inputs.py")),
    )


def test_mapping_is_frame_specific_and_blind_to_depth(examples):
    prep, _ = examples
    points = pd.DataFrame(
        dict(
            frame=[11, 11, 12, 12],
            particle_id=[10, 20, 10, 20],
            x_px=[90.0, 100.0, 95.0, 98.0],
            y_px=64.0,
            z_um=4000.0,
        )
    )
    # An observation on the gate is eligible. A positional tie across frames
    # cannot carry over the preceding observation's identity.
    tracks = pd.DataFrame(
        dict(
            track_id=[8, 7, 8, 7],
            frame=[12, 11, 11, 12],
            x=[95.0, 82.0, 99.0, 98.0],
            y=64.0,
            z=[1000.0, 0.0, 1.0, 900.0],
            diameter_px=5.0,
        )
    )
    mapped = prep["match_observations"](tracks, points)
    assert list(mapped.itertuples(index=False, name=None)) == [
        (11, 7, 10),
        (11, 8, 20),
        (12, 8, 10),
        (12, 7, 20),
    ]
    other = prep["match_observations"](tracks.assign(z=1.0, diameter_px=20.0), points)
    pd.testing.assert_frame_equal(mapped, other)
    assert len(prep["match_observations"](tracks.assign(x=[95.0, 81.99, 99.0, 98.0]), points)) == 3


def test_shared_interval_includes_last_historical_plane(examples):
    _, comparison = examples
    truth = pd.DataFrame(dict(collision_event_id=[9, 2, 3], z_um=[92300.0, 92300.1, 0.0]))
    assigned = pd.DataFrame(dict(projected_event_id=[2, 9], strict_event_id=[9, None]))
    events = comparison["_hits"](260740, truth, assigned)
    assert comparison["_ranges"](events) == {
        "shared": dict(truth=2, projected=1, strict=1),
        "beyond_historical": dict(truth=1, projected=1, strict=0),
    }
    with pytest.raises(ValueError, match="depth"):
        comparison["_ranges"](events.assign(z_um=102301.0))


def test_reject_unverified_settings_and_leaking_fold(examples, tmp_path):
    prep, comparison = examples
    meta = dict(
        seed=260740,
        first_frame=0,
        stop_frame_exclusive=6000,
        truth_observations=1200000,
        xy_gate_px=8.0,
        generated_volume_front_um=74900.0,
        pixel_pitch_um=10.0,
        slice_spacing_um=100.0,
        slice_count=1024,
        reconstruction_first_um={"frozen": 64900.0, "control": 64900.0, "phase": 74900.0},
        depth_source="rim_z_um",
        diameter_source="rim_diameter_um",
        depth_repair="split",
    )
    prep["check_audit"](meta, 260740)
    for key, value in [("stop_frame_exclusive", 200), ("depth_source", "raw"), ("xy_gate_px", 20.0)]:
        with pytest.raises(ValueError, match="three-way"):
            prep["check_audit"]({**meta, key: value}, 260740)
    info = {"scenes": {"260740": {"fold": {"training_scenes": [260740, 260741]}}}}
    with pytest.raises(ValueError, match="saved fold"):
        comparison["_load_model"](tmp_path, 260740, info)


def test_paired_changes_count_matched_events_not_differences_of_totals(examples):
    _, comparison = examples
    table = pd.DataFrame(
        dict(
            scene_id=260740,
            collision_event_id=[5, 6, 7, 8],
            z_um=[0.0, 92300.0, 500.0, 93000.0],
            projected=[True, True, True, False],
            strict=[True, False, True, False],
        )
    )
    others = table.assign(strict=[False, True, True, True])
    methods = {"published": table, "control": others, "aligned": others}
    result = comparison["paired_changes"](methods)
    assert result["shared"]["strict"]["published_to_control"] == dict(both=1, gained=1, lost=1, neither=0)
    assert result["beyond_historical"]["strict"]["published_to_aligned"]["gained"] == 1
    assert result["shared"]["strict"]["control_to_aligned"]["gained"] == 0
    with pytest.raises(ValueError, match="unique truth"):
        comparison["paired_changes"]({**methods, "aligned": others.iloc[::-1]})


def test_velocity_replay_only_accepts_position_and_blend_weight_changes(examples):
    _, comparison = examples
    original = pd.DataFrame(
        dict(x_um=[11.0], y_um=[100.0], z_um=[81.0], score=[0.75], child_frame=[8], offset_xy_weight=[0.1])
    )
    changed = original.assign(x_um=15.0, y_um=103.0, offset_xy_weight=0.4)
    check = comparison["_check_replay"]
    check(changed, original, True)
    with pytest.raises(AssertionError):
        check(changed, original, False)
    for field in ("score", "child_frame", "z_um"):
        with pytest.raises(AssertionError):
            check(changed.assign(**{field: original[field] + 1}), original, True)


def test_input_comparison_checks_budget_before_opening_projects(examples, tmp_path):
    _, comparison = examples
    for n in (-1, 1.5, True):
        with pytest.raises(ValueError, match="nonnegative integers"):
            comparison["compare"](tmp_path, tmp_path, tmp_path / "out", review_budgets=[n])
    with pytest.raises(ValueError, match="trained-on"):
        comparison["compare"](tmp_path, tmp_path, tmp_path / "out", onset_model=tmp_path)


def test_onset_replay_restores_the_original_time_and_position(examples):
    _, comparison = examples
    original = pd.DataFrame(
        dict(
            x_um=[120.0],
            y_um=[540.0],
            z_um=[250.0],
            candidate_frame=[12],
            child_frame=[12],
            parent_frame=[9],
            score=[0.9],
            exact_frame_score=[0.1],
            offset_xy_weight=[0.15],
        )
    )
    changed = original.assign(
        prior_contact_frame=12,
        prior_contact_x_um=120.0,
        prior_contact_y_um=540.0,
        onset_margin=0.4,
        candidate_frame=15,
        x_um=240.0,
        y_um=520.0,
    )
    check = comparison["_check_replay"]
    check(changed, original, False)
    with pytest.raises(AssertionError):
        check(changed.assign(prior_contact_frame=11), original, True)
    with pytest.raises(AssertionError):
        check(changed.assign(prior_contact_x_um=135.0), original, False)
