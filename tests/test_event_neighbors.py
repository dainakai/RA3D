import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from ra3d import event_neighbors
from ra3d._core.matching import candidate_truth_adjacency
from ra3d.evaluation import event_curve


def _tables(rng, n, m):
    def points(k):
        return pd.DataFrame(
            dict(
                frame=rng.integers(-4, 5, k),
                x_um=60 * rng.integers(-2, 3, k),
                y_um=80 * rng.integers(-2, 3, k),
                z_um=500 * rng.integers(-2, 3, k),
            ),
            index=rng.permutation(k) + 10,
        )

    pred = points(n).rename(columns={"frame": "candidate_frame"})
    pred["score"] = rng.integers(0, 5, n) / 4
    truth = points(m)
    truth["collision_event_id"] = rng.permutation(m) + 100
    return pred, truth


def test_time_windows_preserve_reference_neighbors_across_small_blocks(monkeypatch):
    monkeypatch.setattr(event_neighbors, "_PAIR_BLOCK", 3)
    rng = np.random.default_rng(230)
    for k in range(50):
        pred, truth = _tables(rng, rng.integers(0, 25), rng.integers(0, 17))
        t, xy, z = [(0, 0, 0), (2, 100, 500), (5, 350, 15000)][k % 3]
        limits = dict(frame_tolerance=t, xy_tolerance_um=xy, z_tolerance_um=z)
        assert event_neighbors.event_neighbors(pred, truth, **limits) == candidate_truth_adjacency(
            pred, truth, **limits
        )


def test_closed_cylinder_large_frame_numbers_and_equal_cost_order(monkeypatch):
    monkeypatch.setattr(event_neighbors, "_PAIR_BLOCK", 2)
    lo, hi = -(2**63), 2**63 - 1
    pred = pd.DataFrame(dict(candidate_frame=[lo, 2**54, hi], x_um=0, y_um=0, z_um=0))
    truth = pd.DataFrame(
        dict(
            frame=[hi - 2, lo + 2, hi - 1, hi - 2, hi - 3, 2**54 + 3, 2**54 - 2, hi],
            x_um=[60, 60, 0, -60, 0, 0, 0, 0],
            y_um=[80, 80, 0, -80, 0, 0, 0, 0],
            z_um=[500, 500, 0, -500, 0, 0, 0, 501],
        )
    )
    result = event_neighbors.event_neighbors(
        pred, truth, frame_tolerance=2, xy_tolerance_um=100, z_tolerance_um=500
    )
    assert result == {0: [1], 1: [6], 2: [2, 0, 3]}


def test_earlier_match_can_switch_truth_to_admit_another_prediction():
    pred = pd.DataFrame(dict(candidate_frame=1, x_um=[40, 500, 0], y_um=0, score=[0.9, 0.7, 0.6]))
    truth = pd.DataFrame(dict(frame=1, x_um=[0, 100], y_um=0))
    curve, summary = event_curve({0: pred}, {0: truth}, xy_tolerance_um=60)
    assert curve.matched_events.tolist() == [1, 1, 2]
    assert summary["event_ap"] == pytest.approx(0.5 + 1 / 3)
    assert "z_um" not in pred and "z_um" not in truth


@pytest.mark.parametrize("projected", [True, False])
def test_tied_prefixes_against_independent_per_scene_assignment(projected):
    rng = np.random.default_rng(881)
    for _ in range(10):
        scenes = [_tables(rng, n, m) for n, m in [(22, 10), (15, 7), (5, 0), (0, 3)]]
        pred, truth = (dict(enumerate(group)) for group in zip(*scenes, strict=True))
        curve, _ = event_curve(
            pred, truth, projected_xy=projected, frame_tolerance=2, xy_tolerance_um=100, z_tolerance_um=500
        )
        scores = np.concatenate([p.score.to_numpy() for p in pred.values()])
        np.testing.assert_array_equal(curve.threshold, np.unique(scores)[::-1])
        for row in curve.itertuples():
            assert row.predicted_events == (scores >= row.threshold).sum()
            matched = 0
            for proposals, labels in scenes:
                p = proposals.loc[proposals.score.ge(row.threshold)]

                def difference(field, source=p, targets=labels):
                    name = "candidate_frame" if field == "frame" else field
                    return source[name].to_numpy()[:, None] - targets[field].to_numpy()

                allowed = (np.abs(difference("frame")) <= 2) & (
                    np.hypot(difference("x_um"), difference("y_um")) <= 100
                )
                if not projected:
                    allowed &= np.abs(difference("z_um")) <= 500
                matched += allowed[linear_sum_assignment(allowed, maximize=True)].sum()
            assert row.matched_events == matched
