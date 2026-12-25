"""Physical consistency and competition use only the refined scene's proposal information."""

import numpy as np
import pandas as pd
import pytest

from ra3d.config import Units
from ra3d.event_context import _competitors, _contact_checks, contextual_features


def events():
    return pd.DataFrame(
        dict(
            candidate_frame=[10, 13, 15, 19, 18],
            candidate_frame_before_refinement=[8, 12, 17, 20, 18],
            vanished_end_frame=[11] * 5,
            x_um=[100.0, 220, 450, 700, 350],
            y_um=[100.0, 260, 100, 100, 100],
            z_um=[0.0, 600, 1500, 2200, 2201],
            x_um_before_refinement=[90.0] * 5,
            y_um_before_refinement=[100.0] * 5,
            z_um_before_refinement=[0.0] * 5,
            vanished_track_id=[9, 11, 13, 10, 9],
            survivor_track_id=[10, 12, 14, 20, 21],
            score=[0.7, 0.25, 0.2, 0.5, 0.99],
            base_score=[0.8, 0.6, 0.9, 0.55, 0.97],
            synth_seed=[88] * 5,
        )
    )


def test_rivals_exclude_self_include_boundaries_and_check_both_parent_roles():
    p = events()
    result = _competitors(p)
    x = result.iloc[0]
    assert x.close_count == 1 and x.close_score == 0.25
    assert x.near_count == 2 and x.near_base_score == 0.9
    assert x.near_score_margin == pytest.approx(0.45)
    assert x.related_count == 1 and x.related_score == 0.5
    assert result.iloc[3].related_score == 0.7
    assert _competitors(p.iloc[:1]).iloc[0].near_score == 0
    pd.testing.assert_frame_equal(_competitors(p.iloc[::-1]).iloc[::-1].reset_index(drop=True), result)


def test_contact_checks_use_motion_at_corrected_time_and_calibrated_width():
    p = events().iloc[:1]
    data = {}
    for span in [16, 30]:
        data[f"fit{span}_vanished_diameter"] = 12.0
        data[f"fit{span}_survivor_diameter"] = 8.0
        for key, x in [
            ("child_velocity", 5),
            ("child_offset", 0),
            ("center_offset", 2),
            ("velocity_change", -1),
            ("separation", 14),
            ("approach", -2),
        ]:
            for axis in "xyz":
                data[f"motion{span}_{key}_{axis}"] = x if axis == "x" else 0.0
        data[f"motion{span}_xy_contact_time"] = 1.5
        data[f"motion{span}_xyz_contact_time"] = 2.0
    motion = pd.DataFrame([data])
    result = _contact_checks(p, motion, Units(image_size_px=32, pixel_pitch_um=4.0))
    assert result.shape == (1, 46)
    x = result.iloc[0]
    assert x.edge_distance == 28 and x.time_step == 2 and x.time_to_end == 1
    assert x.fit16_child_xy == x.fit16_center_xy == x.fit16_disagreement_xy == 0
    assert x.fit30_xyz_gap == 0 and x.fit30_xy_delay == 0.5 and x.fit30_xyz_delay == 0
    motion["motion16_child_velocity_x"] = np.nan
    assert np.isnan(_contact_checks(p, motion, Units()).iloc[0].fit16_child_xy)


def test_context_cannot_mix_scenes_or_indices():
    p = events()
    with pytest.raises(ValueError, match="aligned"):
        contextual_features(p, p.iloc[::-1])
    with pytest.raises(ValueError, match="one scene"):
        contextual_features(p.assign(synth_seed=range(len(p))), p)
    with pytest.raises(ValueError, match="signed motion"):
        contextual_features(p, p)
