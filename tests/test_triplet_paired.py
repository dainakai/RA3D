"""Do not let better localizations change which annotation enters the paired errors."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from ra3d.config import GEOMETRY_COLUMNS


def test_paired_errors_keep_verifiable_original_matches_and_reject_ranking_changes(monkeypatch):
    helpers = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(helpers))
    paired_errors = runpy.run_path(str(helpers / "compare_triplet_offsets.py"))["paired_errors"]
    observations, truth, mapping = runpy.run_path(
        str(Path(__file__).with_name("test_triplet_identities.py"))
    )["data"]()
    mapping.loc[(mapping.frame == 10) & (mapping.observed_track_id == 3), "source_particle_id"] = 100
    refined = observations.copy()
    for key in GEOMETRY_COLUMNS:
        refined["child_" + key] = observations[key]
    refined.loc[1, "z_um"] = 50.0
    learned = refined.assign(child_frame=observations.candidate_frame)
    learned.loc[1, "candidate_frame"] = 9
    learned.loc[1, "x_um"] = 700.0
    assigned, errors = paired_errors(10, observations, refined, learned, truth, mapping, 0.4)
    assert len(assigned) == 3
    assert errors.candidate_id.tolist() == ["far"]
    assert errors.projected_event_id.tolist() == [22]
    np.testing.assert_array_equal(errors.learned_xy_um, [700.0])
    np.testing.assert_array_equal(errors.observed_z_um, [900.0])
    np.testing.assert_array_equal(errors.refined_z_um, [50.0])
    np.testing.assert_array_equal(errors.learned_frames, [-1])
    _, empty = paired_errors(10, observations, refined, learned, truth, mapping.iloc[:0], 0.4)
    assert empty.empty
    with pytest.raises(ValueError, match="Changed scores"):
        paired_errors(10, observations, refined, learned.assign(score=0.4), truth, mapping, 0.4)
