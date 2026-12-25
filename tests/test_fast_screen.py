"""Invariants of early candidate selection in the CPU trajectory models."""

import math

import numpy as np
import pandas as pd
import pytest

from ra3d.cascade import shortlist
from ra3d.config import KEY_COLUMNS
from ra3d.track_model import _screen_rows, fast_screen_mask


def reference(rows):
    order = sorted(range(len(rows)), key=lambda i: (-rows[i][3], rows[i][2], i))
    seen = set()
    selected = set(order[: math.ceil(len(rows) / 5)])
    for i in order:
        a, b, frame, _ = rows[i]
        group = (a, b, frame // 5)
        if group not in seen:
            selected.add(i)
            seen.add(group)
    return [i in selected for i in range(len(rows))]


def test_global_union_and_ordered_pair_bins_preserve_original_sequence():
    a, b = 2**42, 2**44
    rows = [
        (a, b, 4, 0.99),
        (a, b, 3, 0.93),
        (a, b, 1, 0.93),
        (a, b, 2, 0.93),
        (a, b, 0, 0.2),
        (a, b, -1, 0.3),
        (a, b, -5, 0.3),
        (a, b, 5, 0.03),
        (b, a, 2, 0.02),
        (a, b, 109, 0.3),
        (b, a, 1, 0.02),
    ]
    data = pd.DataFrame(rows, columns=KEY_COLUMNS + ["stage1_score"], index=[22] * len(rows))
    result = fast_screen_mask(data.assign(static_score=np.arange(len(rows)), truth_hint=True))
    # Top three in the same bin. The remaining bins and reverse pair survive.
    assert np.flatnonzero(result).tolist() == [0, 2, 3, 6, 7, 9, 10]
    assert result.tolist() == reference(rows)
    assert fast_screen_mask(data.iloc[:0]).size == 0


def test_matches_scalar_selection_including_global_ties():
    rng = np.random.default_rng(71)
    rows = [
        (int(v), int(s), int(f), int(q) / 10)
        for v, s, f, q in zip(
            rng.integers(0, 8, 5000),
            rng.integers(10, 20, 5000),
            rng.integers(-20, 45, 5000),
            rng.integers(0, 11, 5000),
            strict=True,
        )
    ]
    data = pd.DataFrame(rows, columns=KEY_COLUMNS + ["stage1_score"]).drop_duplicates(KEY_COLUMNS)
    assert fast_screen_mask(data).tolist() == reference(list(data.itertuples(index=False, name=None)))


@pytest.mark.parametrize("invalid", [-0.01, 1.001, np.inf, np.nan])
def test_fast_screen_rejects_bad_probabilities(invalid):
    data = pd.DataFrame([(4, 9, 14, invalid)], columns=KEY_COLUMNS + ["stage1_score"])
    with pytest.raises(ValueError, match="probabilities|nonfinite"):
        fast_screen_mask(data)


def test_inference_selection_matches_full_ranking_for_ties_and_partial_groups():
    rng = np.random.default_rng(220)
    n = 2000
    wide = pd.DataFrame(
        {
            "vanished_track_id": 2**54 + rng.integers(0, 8, n),
            "survivor_track_id": 2**54 + rng.integers(8, 16, n),
            "candidate_frame": rng.integers(-25, 25, n),
            "x_um": 1.0,
            "y_um": 2.0,
            "z_um": 3.0,
            "xy_dist_um": rng.choice([300.0, 1200.0, 1500.0], size=n),
            "z_dist_um": 0.0,
            "effective_margin_um": 1200.0,
            "time_offset_frame": rng.integers(-13, 14, n),
            "post_survival_frames": 1,
        },
        index=np.zeros(n, dtype=int),
    ).drop_duplicates(KEY_COLUMNS)
    wide["source"] = np.arange(len(wide))
    for scores in (np.zeros(len(wide)), rng.integers(0, 6, len(wide)) / 5, rng.random(len(wide))):
        for fraction in (0.0, 0.0001, 0.4, 0.99999, 1.0):
            expected = shortlist(wide, scores, fraction)
            for fast in (False, True):
                rows, size = _screen_rows(wide, scores, fraction, fast=fast)
                assert size == len(expected)
                selected = expected.loc[fast_screen_mask(expected)] if fast else expected
                np.testing.assert_array_equal(rows, selected.source)


def test_inference_selection_validates_inputs_before_partitioning():
    data = pd.DataFrame({"candidate_frame": [1, 2]})
    with pytest.raises(ValueError, match="fraction"):
        _screen_rows(data, [0.4, 0.5], 1.1, fast=False)
    for invalid in ([1.0], [0.9, np.nan], [np.inf, 0.0], [-0.01, 0.1], [0.9, 1.01]):
        with pytest.raises(ValueError, match="probability"):
            _screen_rows(data, invalid, 0.4, fast=True)
