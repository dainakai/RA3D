"""Preserve the paper's ordering rules and the meaning of a retained source index."""

from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from ra3d._core import policy

pytestmark = pytest.mark.skipif(find_spec("ra3d._native") is None, reason="Optional CPU extension")


def predictions(data, native, **settings):
    return policy.temporal_mode_predictions(
        data,
        seed=23,
        method="adjusted",
        native=native,
        config={
            "pair_mode_gap_frames": 3,
            "maximum_modes_per_vanished_track": 3,
            "coordinate_frame_tolerance": 2,
            "coordinate_xy_tolerance_um": 5.0,
            "coordinate_z_tolerance_um": 42.0,
            **settings,
        },
    )


def check_selection(data, monkeypatch, *, fallback=False, **settings):
    expected, counts = predictions(data, False, **settings)
    calls = []
    original = policy._select_pandas

    def record(*args):
        calls.append(True)
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(policy, "_select_pandas", record)
        actual, audit = predictions(data, True, **settings)
    assert bool(calls) == fallback
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert counts == audit
    return actual, audit


def example():
    data = pd.DataFrame(
        [
            # Ties between different pairs follow source order, regardless of survivor ID.
            (1, 9, 4, 0.0, 0.0, 0.0, 0.9),
            (1, 8, 4, 4.0, 0.0, 0.0, 0.9),
            (1, 9, 1, -1.0, 0.0, 0.0, 0.4),
            (1, 9, 7, 1.0, 0.0, 0.0, 0.9),
            (1, 9, 11, 100.0, 0.0, 0.0, 0.8),
            (1, 7, 21, 200.0, 0.0, 0.0, 0.4),
            # The suppressed row at x=4 must not suppress x=8.
            (2, 3, 6, 8.0, 0.0, 0.0, 0.7),
            (3, 7, 6, 8.0, 0.0, 42.0, 0.6),
            (4, 5, 6, 8.0, 0.0, 42.1, 0.5),
        ],
        columns="vanished_track_id survivor_track_id candidate_frame x_um y_um z_um base_percentile".split(),
    )
    data.index = pd.Index(10 * np.arange(len(data)) + 25, name="row")
    return data


def test_native_chain_gaps_earliest_ties_and_suppressed_ranks(monkeypatch):
    out, audit = check_selection(example(), monkeypatch)
    assert out._source_index.tolist() == [0, 4, 6, 8]
    assert out._lineage_rank.tolist() == [0, 2, 0, 0]
    assert out._temporal_mode.tolist() == [1, 2, 1, 1]
    assert out._new_temporal_mode.tolist() == [0, 1, 1, 1]
    assert audit["temporal_pair_modes"] == 7 and audit["post_vanished_cap"] == 6


@pytest.mark.parametrize("suppress", [True, False])
def test_native_temporal_modes_keep_tied_and_shuffled_source_rows(monkeypatch, suppress):
    rng = np.random.default_rng(4179)
    n = 6001
    data = pd.DataFrame(
        dict(
            vanished_track_id=rng.integers(0, 120, size=n) + 2**60,
            survivor_track_id=rng.integers(0, 10, size=n) - 2**61,
            candidate_frame=rng.integers(0, 32, size=n) - 2**47,
            x_um=rng.uniform(0, 50, size=n),
            y_um=rng.uniform(0, 50, size=n),
            z_um=rng.uniform(0, 200, size=n),
            base_percentile=rng.integers(0, 9, size=n) / 8,
        )
    )
    for k in [0, 1, 6]:
        check_selection(
            data,
            monkeypatch,
            pair_mode_gap_frames=k,
            maximum_modes_per_vanished_track=k,
            coordinate_suppression=suppress,
        )


def test_native_policy_uses_reference_for_ambiguous_limits_and_older_builds(monkeypatch):
    from ra3d import _native

    data = example()
    for xy in [5.0, np.nextafter(5.0, 0), np.nextafter(5.0, 6)]:
        boundary = data.copy()
        boundary.iloc[1, 3:5] = [3.0, 4.0]
        check_selection(boundary, monkeypatch, fallback=True, coordinate_xy_tolerance_um=xy)
    check_selection(data.iloc[:0], monkeypatch, fallback=True)
    check_selection(data.astype({"candidate_frame": "int32"}), monkeypatch, fallback=True)
    for value in [10**9, 2**58]:
        changed = data.copy()
        changed.loc[changed.index[-1], "candidate_frame"] = value
        check_selection(changed, monkeypatch, fallback=True)
    monkeypatch.delattr(_native, "temporal_selection")
    check_selection(data, monkeypatch, fallback=True)


def test_native_policy_rejects_wrong_buffer_dimensions_and_handles_strided_ids():
    from ra3d import _native
    from ra3d.native_cpu import _long_long

    original = np.arange(30, dtype=np.int64).reshape(3, 10).T[::2]
    keys = _long_long(original)
    assert memoryview(keys).format == "q" and keys.flags.c_contiguous
    np.testing.assert_array_equal(keys, original)
    xyz = np.zeros((5, 3), dtype=float)
    scores = np.ones(5)

    def select(k, p, s):
        return _native.temporal_selection(k, p, s, 3, 3, 2, 5.0, 42.0)

    assert select(keys, xyz, scores) is not None
    for k, p, s in [
        (keys[:4], xyz, scores),
        (keys.astype(np.int32), xyz, scores),
        (keys, xyz.T.copy(), scores),
        (keys, xyz, scores.reshape(5, 1)),
        (keys, xyz, scores.astype(np.float32)),
    ]:
        with pytest.raises(ValueError):
            select(k, p, s)
    scores[2] = np.nan
    assert select(keys, xyz, scores) is None
