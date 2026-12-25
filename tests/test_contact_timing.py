"""Known transition times, missing observations and identity at the edge of a recording."""

import numpy as np
import pandas as pd
import pytest

from ra3d._core.windows import TrackIndex
from ra3d.config import Units
from ra3d.contact_timing import _observations, _split_cost, timing_columns
from ra3d.event_context import contextual_features


@pytest.mark.parametrize("first_child", [-5, 0, 3])
def test_parent_to_child_transition_is_relative_to_current_frame(first_child):
    offsets = np.arange(-8, 9)[None, :]
    before = (offsets >= first_child).astype(float) * 20
    after = (offsets < first_child).astype(float) * 20
    stats = _split_cost(before, after, np.ones_like(before, dtype=bool))
    assert stats["best"][0] == first_child
    assert stats["mean"][0] == pytest.approx(first_child, abs=0.0001)
    assert stats["peak"][0] > 0.98
    assert stats["gain_at_zero"][0] == abs(first_child) * 5


def test_unobserved_frames_add_no_cost_or_false_evidence():
    offsets = np.arange(-8, 9)[None, :]
    before = (offsets >= 2).astype(float) * 20
    after = (offsets < 2).astype(float) * 20
    valid = (offsets < 0) | (offsets > 2)
    stats = _split_cost(before, after, valid)
    assert stats["mean"][0] == pytest.approx(1.5)
    assert stats["spread"][0] > 1.0
    assert stats["peak"][0] < 0.25
    before[~valid] = np.nan
    after[~valid] = 1e6
    modified = _split_cost(before, after, valid)
    for key in stats:
        np.testing.assert_array_equal(stats[key], modified[key])
    assert all(np.isnan(v[0]) for v in _split_cost(before, after, abs(offsets) == 4).values())


def test_lookup_never_borrows_observations_from_another_track():
    table = pd.DataFrame(
        [(11, 6, 10, 20, 3, 2), (3, 5, 20, 30, 4, 3), (11, 8, 30, 50, 6, 4), (38, 9, 9, 4, 7, 6)],
        columns=["track_id", "frame", "x", "y", "z", "diameter_px"],
    )
    events = pd.DataFrame({"candidate_frame": [7, 5, 9], "survivor_track_id": [11, 3, 38]})
    valid, points, sizes = _observations(
        TrackIndex(table), events, Units(pixel_pitch_um=8, slice_spacing_um=60)
    )
    assert [np.flatnonzero(x).tolist() for x in valid] == [[7, 9], [8], [8]]
    np.testing.assert_array_equal(points[0][valid[0]], [[80, 160, 180], [240, 400, 360]])
    np.testing.assert_array_equal(sizes[0][valid[0]], [16, 32])


def test_manifest_guard_rejects_unversioned_timing_inputs():
    with pytest.raises(ValueError, match="contact timing"):
        timing_columns({"contact_timing": None}, enabled=False)
    with pytest.raises(ValueError, match="contact timing"):
        timing_columns({}, enabled=True)
    assert timing_columns({}, enabled=False) == []
    with pytest.raises(ValueError, match="aligned"):
        contextual_features(pd.DataFrame(index=[1]), pd.DataFrame(index=[3]), contact_timing=True)
