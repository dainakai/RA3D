"""Check the independent synthetic input and labels used in the local triplet walkthrough."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table
from ra3d.physical_tracks import normalize_tracks
from ra3d.tracks import read_tracks
from ra3d.triplets import triplet_features


def test_physical_demo_preserves_every_observation(tmp_path):
    make_demo = runpy.run_path(str(Path(__file__).parents[1] / "examples/make_triplet_demo.py"))["make_demo"]
    make_demo(tmp_path / "physical", physical=True)
    make_demo(tmp_path / "indexed")
    table = read_table(tmp_path / "physical/tracks.csv")
    tracks = normalize_tracks(table, event_origin_um=0)
    expected = read_tracks(tmp_path / "indexed/tracks.csv")
    pd.testing.assert_frame_equal(tracks, expected, check_dtype=False, rtol=0, atol=1e-12)
    assert (tmp_path / "physical/truth.csv").read_bytes() == (tmp_path / "indexed/truth.csv").read_bytes()


def test_demo_preserves_contact_truth_when_the_second_child_first_appears_late(tmp_path):
    example = Path(__file__).parents[1] / "examples" / "make_triplet_demo.py"
    make_demo = runpy.run_path(str(example))["make_demo"]
    reference = None
    for delay in [0, 1, 2]:
        folder = tmp_path / str(delay)
        make_demo(folder, delay)
        tracks = read_tracks(folder / "tracks.csv")
        truth = read_table(folder / "truth.csv")
        assert len(tracks) == 472 - delay
        assert tracks.frame.nunique() == 128 and tracks.track_id.nunique() == 8
        assert tracks.loc[tracks.track_id == 23, "frame"].min() == 92 + delay
        assert truth.frame.tolist() == [36, 92]
        assert truth.z_um.tolist() == [30200, 70200]
        if reference is None:
            reference = truth
        pd.testing.assert_frame_equal(truth, reference)
        sizes = tracks.groupby("track_id").diameter_px.first()
        for first in (11, 21):
            assert np.isclose(sizes[first] ** 3 + sizes[first + 1] ** 3, sizes[first + 2] ** 3)
        candidates, _ = triplet_features(tracks, DepthCalibration(74900, 74900))
        assert {13, 23}.issubset(candidates.child_track_id)
        assert not candidates.child_track_id.isin([31, 32]).any()
        with pytest.raises(FileExistsError):
            make_demo(folder, delay)
    with pytest.raises(ValueError, match="delay"):
        make_demo(tmp_path / "bad", 4)


def test_overlap_demo_keeps_physical_contact_and_changes_observations_only(tmp_path):
    make_demo = runpy.run_path(str(Path(__file__).parents[1] / "examples/make_triplet_demo.py"))["make_demo"]
    make_demo(tmp_path / "reference")
    make_demo(tmp_path / "overlap", overlap=True)
    assert (tmp_path / "reference/truth.csv").read_bytes() == (tmp_path / "overlap/truth.csv").read_bytes()
    raw = read_tracks(tmp_path / "overlap/tracks.csv")
    assert len(raw) == 467 and raw.track_id.nunique() == 7
    assert raw.loc[raw.track_id == 11, "frame"].max() == 33
    path = raw.loc[raw.track_id == 12].set_index("frame")
    assert path.loc[34, "diameter_px"] == 14.0 and path.loc[35, "diameter_px"] == 15.5
    assert 36 not in path.index and np.isclose(path.loc[37, "diameter_px"] ** 3, 10**3 + 14**3)
    events, _ = triplet_features(raw, DepthCalibration(74900, 74900))
    assert {35, 37}.issubset(events.loc[events.child_track_id == 12, "candidate_frame"])
