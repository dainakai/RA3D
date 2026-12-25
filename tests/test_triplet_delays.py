"""Backprojection labels use only observed motion and training annotations."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ra3d.triplet_delays import DelayedVerifier, delayed_matches
from ra3d.triplet_model import _MotionSample, _fit_motion


def test_only_add_delayed_contacts_after_the_parents_at_the_exact_frame():
    t = 2**55
    truth = pd.DataFrame(dict(collision_event_id=[3, 8], frame=t, x_um=0.0, y_um=0.0, z_um=0.0))
    # The last child falls inside each axis' tolerance but outside the XY circle.
    children = pd.DataFrame(
        dict(
            candidate_frame=[t + 1, t + 2, t + 2, t + 3, t + 1, t + 2, t + 2, t + 1, t + 1],
            parent_frame=[t - 1, t - 1, t, t - 1, t - 1, t - 2, t - 2, t - 1, t - 1],
            x_um=[200, 300, 300, 300, 200, 450, 451, 200, 280],
            y_um=[0, 0, 0, 0, 0, 0, 0, 0, 80],
            z_um=[500, -500, 0, 0, 501, 0, 0, 0, 0],
        ),
        index=np.arange(9) + 17,
    )
    x = pd.DataFrame(
        {f"raw_{role}_velocity_{axis}": 0.0 for role in "abc" for axis in "xy"}, index=children.index
    )
    x["raw_c_velocity_x"] = [200, 150, 150, 150, 200, 300, 300, 200, 200]
    targets = np.zeros(len(x), dtype=np.uint8)
    targets[7] = 1
    before = children.copy()
    result = delayed_matches(children, x, truth, targets)
    np.testing.assert_array_equal(result, [True, True, False, False, False, True, False, False, False])
    assert targets.sum() == 1
    pd.testing.assert_frame_equal(before, children)
    assert not delayed_matches(children, x, truth.iloc[:0], targets).any()
    assert not len(delayed_matches(children.iloc[:0], x.iloc[:0], truth, targets[:0]))


def test_delayed_fit_keeps_original_labels_and_discounts_only_added_examples(monkeypatch):
    calls = []

    def capture(matrices, targets, parameters, weights):
        calls.append((np.concatenate(targets), weights.copy()))
        return SimpleNamespace(feature_names_in_=list(matrices[0]))

    monkeypatch.setattr("ra3d.triplet_model._fit_arrays", capture)
    training = {}
    for case, scale in (("clean", 1.0), ("diameter", 0.25)):
        training[case] = _MotionSample(
            pd.DataFrame(dict(a=[1, 2, 3])),
            np.array([1, 0, 0], dtype=np.uint8),
            np.array([3, 1, 1]) * scale,
            None,
            delayed=np.array([False, True, False]),
        )
    model, _, _ = _fit_motion({1: training}, True, False)
    assert isinstance(model, DelayedVerifier)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], [1, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(calls[1][0], [1, 1, 0, 1, 1, 0])
    np.testing.assert_array_equal(calls[0][1], [3, 1, 1, 0.75, 0.25, 0.25])
    np.testing.assert_array_equal(calls[1][1], [3, 0.25, 1, 0.75, 0.0625, 0.25])


def test_mean_log_odds_is_stable_near_zero_and_one():
    a = SimpleNamespace(feature_names_in_=["x"], decision_function=lambda x: np.array([-900.0, 800.0]))
    b = SimpleNamespace(feature_names_in_=["x"], decision_function=lambda x: np.array([898.0, -800.0]))
    p = DelayedVerifier(a, b).predict_proba(pd.DataFrame(dict(x=[0, 1])))
    np.testing.assert_array_equal(p[:, 1], expit([-1.0, 0.0]))
    b.feature_names_in_ = ["y"]
    with pytest.raises(ValueError, match="different features"):
        DelayedVerifier(a, b)
