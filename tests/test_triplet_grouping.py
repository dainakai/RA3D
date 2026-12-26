"""Exact triplet grouping, suppression, and ownership across score ties."""

import numpy as np
import pandas as pd
import pytest

from ra3d.triplet_model import _blocked, _suppress
from ra3d.triplet_motion import EVIDENCE_FLOOR, FIT_FLOOR, _competition


def competition_inputs():
    a = 2**53
    events = pd.DataFrame(
        dict(
            candidate_frame=[7, 7, 7, 7, 7, 7, 11, 7],
            child_track_id=[a, a + 1, a, a, a, a, a, a + 2],
            small_parent_track_id=[1, 1, 2, 1, 1, 2, 2, 1],
            large_parent_track_id=3,
            x_um=0.0,
            y_um=0.0,
            z_um=0.0,
        ),
        index=[31, 29, 17, 11, 7, 5, 3, 2],
    )
    features = pd.DataFrame(
        dict(
            lag=[1, 7, 3, 7, 1, 11, 3, 1],
            small=np.arange(len(events)),
            large=5,
            child=6,
            same_small=False,
        ),
        index=events.index,
    )
    return events, features


def test_winners_keep_lower_scoring_evidence_in_score_order():
    events, features = competition_inputs()
    scores = np.array([EVIDENCE_FLOOR, 0.5, 0.7, 0.7, 0.0009, 0.002, FIT_FLOOR, 0.002])
    best, raw, q = _competition(events, features, scores)
    np.testing.assert_array_equal(best.child_track_id, [2**53, 2**53 + 1, 2**53])
    assert best.candidate_frame.tolist() == [7, 7, 11]
    assert raw.raw_small.tolist() == [2, 1, 6]
    assert best.raw_small.equals(raw.raw_small)
    assert q.q_count.tolist() == [4, 1, 1]
    assert q.q_prior.tolist() == [0.7, 0.5, FIT_FLOOR]
    assert q.q_runner.tolist() == [0.7, 0.0, 0.0]
    assert q.q_gap.iloc[0] == 0
    assert q.q_same_number.tolist() == [2, 1, 1]
    assert q.q_unrelated_number.tolist() == [2, 0, 0]
    assert q.q_sum.iloc[0] == 0.7 + 0.7 + 0.002 + EVIDENCE_FLOOR
    assert q.q_same_evidence.iloc[0] == 0.7 + 0.002
    assert q.q_unrelated_evidence.iloc[0] == 0.7 + EVIDENCE_FLOOR
    assert q.loc[0, ["q_q1", "q_q3", "q_q7", "q_q11"]].tolist() == [EVIDENCE_FLOOR, 0.7, 0.7, 0.002]


@pytest.mark.parametrize("score", [0.0, EVIDENCE_FLOOR])
def test_no_child_reaches_the_fit_floor(score):
    events, features = competition_inputs()
    best, raw, q = _competition(events, features, np.full(len(events), score))
    assert best.empty and raw.empty and q.empty
    assert "raw_lag" in raw and "q_prior" in q


def test_suppression_resolves_long_chains_and_first_owner_across_rounds():
    # Even vertices survive along the chain. The last target is blocked by
    # vertex 61 in round one but vertex 58 has priority and survives later.
    chain = [(i, i + 1) for i in range(60)]
    pairs = np.array([*chain, (61, 62), (58, 62), (59, 62), (60, 62)])
    np.random.default_rng(23).shuffle(pairs)
    owners = np.full(63, -1, dtype=np.int64)
    result = _blocked(63, pairs, owners)
    assert np.flatnonzero(result).tolist() == [*range(1, 61, 2), 62]
    assert owners[result].tolist() == [*range(0, 60, 2), 58]
    assert (owners[~result] == -1).all()
    np.testing.assert_array_equal(_blocked(63, pairs[::-1]), result)


@pytest.mark.parametrize("first_frame", [0, 10**7])
def test_closed_cylinder_excludes_points_inside_the_bounding_ball(first_frame):
    rows = pd.DataFrame(
        dict(
            candidate_frame=np.array([0, 5, 5, 6]) + first_frame,
            x_um=[0.0, 210.0, -351.0, 0.0],
            y_um=[0.0, 280.0, 0.0, 0.0],
            z_um=[0.0, 2000.0, 0.0, 0.0],
            score=[1.0, 0.9, 0.8, 0.7],
        )
    )
    assert _suppress(rows).score.tolist() == [1.0, 0.8, 0.7]
