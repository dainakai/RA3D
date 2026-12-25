"""The noisy replicas must use independent seeds and retain the correct recording boundaries."""

import numpy as np
import pandas as pd
import pytest

from ra3d.measurement_noise import CASES, STRESS_SEED, TRAIN_SEED, perturb_measurements, perturb_with_mapping
from ra3d.triplet_model import _AUGMENTATION, _motion_sample


def rows():
    frames = np.arange(600)
    return pd.DataFrame(
        dict(track_id=frames // 200 + 3, frame=frames, x=1, y=2, z=3, diameter_px=8, source_particle_id=7)
    )


def test_joint_case_reuses_component_draws_after_sorting_and_keeps_original_unchanged():
    raw = rows()
    noisy = {
        case: perturb_measurements(raw.sample(frac=1.0, random_state=3), 42, case, seed=TRAIN_SEED)
        for case in CASES
    }
    pd.testing.assert_frame_equal(raw, rows())
    pd.testing.assert_frame_equal(noisy["clean"], raw.drop(columns="source_particle_id"))
    all_rows = noisy["all"].set_index("frame")
    assert 0 < len(all_rows) < len(raw)
    assert "source_particle_id" not in all_rows
    assert noisy["broken"].track_id.nunique() > raw.track_id.nunique()
    assert raw.groupby(noisy["broken"].track_id).track_id.nunique().max() == 1
    np.testing.assert_array_equal(all_rows.index, noisy["missing"].frame)
    for case, fields in [
        ("xy", ["x", "y"]),
        ("z", ["z"]),
        ("diameter", ["diameter_px"]),
        ("broken", ["track_id"]),
    ]:
        expected = noisy[case].set_index("frame").loc[all_rows.index, fields]
        pd.testing.assert_frame_equal(all_rows[fields], expected, check_exact=True)
    for scene, seed in [(43, TRAIN_SEED), (42, STRESS_SEED)]:
        other = perturb_measurements(raw, scene, "diameter", seed=seed)
        assert not other.diameter_px.equals(noisy["diameter"].diameter_px)
    with pytest.raises(ValueError, match="perturbation"):
        perturb_measurements(raw, 42, "invalid", seed=TRAIN_SEED)


def test_motion_sample_weights_only_upweight_precisely_localized_positives():
    proposals = pd.DataFrame(
        dict(candidate_frame=[5, 5, 7, 8], x_um=[80.0, 81.0, 0.0, 0.0], y_um=0.0, z_um=500.0)
    )
    truth = pd.DataFrame(dict(frame=[5], x_um=0.0, y_um=0.0, z_um=0.0, collision_event_id=4))
    inputs = (proposals, pd.DataFrame(index=proposals.index), {})
    for case, scale in _AUGMENTATION["weights"].items():
        sample = _motion_sample(inputs, truth, case, True)
        np.testing.assert_array_equal(sample.targets, [1, 1, 1, 0])
        np.testing.assert_array_equal(sample.weights, [3 * scale, scale, scale, scale])
    assert _motion_sample(inputs, truth, "clean", False).weights is None


def test_training_fragment_labels_follow_original_rows_and_never_become_features():
    raw = rows().sample(frac=1, random_state=8)
    mapping = raw.loc[raw.frame % 5 != 0, ["track_id", "frame"]].rename(
        columns={"track_id": "observed_track_id"}
    )
    mapping["source_particle_id"] = 2**55 + mapping.frame
    noisy, mapped = perturb_with_mapping(raw, mapping, 42, "all", seed=TRAIN_SEED)
    pd.testing.assert_frame_equal(
        noisy, perturb_measurements(raw, 42, "all", seed=TRAIN_SEED), check_exact=True
    )
    assert "source_particle_id" not in noisy
    expected = noisy.loc[noisy.frame % 5 != 0]
    assert len(mapped) == len(expected) < len(mapping)
    np.testing.assert_array_equal(mapped.observed_track_id, expected.track_id)
    np.testing.assert_array_equal(mapped.source_particle_id, 2**55 + expected.frame)
    assert mapped.observed_track_id.nunique() > raw.track_id.nunique()
