"""Invariants of early candidate selection in the CPU trajectory models."""

import math

import numpy as np
import pandas as pd
import pytest

from ra3d.config import KEY_COLUMNS
from ra3d.track_model import fast_screen_mask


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
