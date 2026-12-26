"""Deterministic physical examples for the extended trajectory model."""

import numpy as np
import pandas as pd
import pytest

from ra3d.config import Units
from ra3d.extended_motion import extended_event_features, stabilize_depth_features


def test_stable_depth_only_changes_tiny_residuals():
    # A real tree split at 3.52e-12 µm fell between these two fits to the
    # same linear motion expressed relative to different depth origins.
    residuals = [2.17e-12, 4.93e-12, np.nan, 0.0, 1e-8, 0.034]
    affected = [
        "base_post_z_rms",
        "base_survivor_delta_v_z",
        "base_survivor_post_z",
        "fit30_vanished_z_mad",
    ]
    preserved = ["base_survivor_speed_z", "motion16_center_offset_z", "base_parents_z", "base_post_xy_rms"]
    features = pd.DataFrame({key: residuals for key in affected + preserved})
    before = features.copy()
    report = stabilize_depth_features(features)
    assert report["zeroed"] == dict.fromkeys(affected, 2)
    assert report["tolerance_um"] == report["tolerance_um_per_frame"] == 1e-8
    assert features.loc[:1, affected].eq(0).all().all()
    pd.testing.assert_frame_equal(features[preserved], before[preserved], check_exact=True)
    pd.testing.assert_frame_equal(features.iloc[2:], before.iloc[2:], check_exact=True)
    assert not any(stabilize_depth_features(features)["zeroed"].values())


def encounter(*, continuation=False):
    # Equal parents converge at f=40, then one stationary, volume-conserving child.
    rows = []
    for f in range(73):
        if f in (13, 23, 29, 46, 52):
            continue
        if f <= 40:
            rows.append((72, f, 100 + f - 40, 200.0, 12.0, 2.0))
            rows.append((19, f, 100 - f + 40, 200.0, 12.0, 2.0))
        else:
            rows.append((19, f, 100.0, 200.0, 12.0, 2.0 * np.cbrt(2.0)))
        if continuation and f == 45:
            rows.append((987, f, 105.0, 200.0, 12.0, 2.0))
    tracks = pd.DataFrame(rows, columns=["track_id", "frame", "x", "y", "z", "diameter_px"])
    proposals = pd.DataFrame(
        [
            dict(
                vanished_track_id=72,
                survivor_track_id=19,
                candidate_frame=40,
                candidate_frame_raw=41,
                vanished_end_frame=40,
                score=0.8,
                base_score=0.7,
                x_um=1000.0,
                y_um=2000.0,
                _lineage_rank=0,
                _policy_score=0.7,
            )
        ],
        index=[38],
    )
    return proposals, tracks


def test_volume_momentum_and_sparse_frame_offsets():
    proposals, tracks = encounter()
    features = extended_event_features(proposals, tracks, tracks, Units(pixel_pitch_um=8))
    assert features.shape == (1, 181)
    assert features.columns.is_unique
    row = features.iloc[0]
    for prefix in ("fit16_", "fit30_"):
        assert row[prefix + "minimum_gap"] == pytest.approx(-16.0)
        assert row[prefix + "relative_speed"] == pytest.approx(16.0)
        assert row[prefix + "center_xy"] == pytest.approx(0.0)
        assert row[prefix + "momentum_xy"] == pytest.approx(0.0)
        assert row[prefix + "diameter_error"] == pytest.approx(0.0)
        assert row[prefix + "contact_time"] == pytest.approx(-1.0, abs=1e-6)
    assert row.extra_raw_offset == 1
    assert row.follow_either_at_5 == 100
    assert row.follow_either_possible == 0


def test_continuation_excludes_both_parents_and_checks_other_ids_on_raw_tracks():
    proposals, tracks = encounter(continuation=True)
    raw = tracks.sample(frac=1, random_state=6)
    features = extended_event_features(proposals, tracks, raw)
    row = features.iloc[0]
    assert row.follow_vanished_at_5 == pytest.approx(0.0)
    assert row.follow_survivor_at_5 == pytest.approx(100.0 / 45.0)
    assert row.follow_vanished_possible == 1
    # The matched observation is on a different track. A depth shift of
    # 230 micrometres adds one normalized distance unit.
    raw.loc[raw.track_id == 987, "z"] += 2.3
    modified = extended_event_features(proposals, tracks, raw.assign(truth_hint=True)).iloc[0]
    assert modified.follow_vanished_at_5 == pytest.approx(1.0)
    assert modified.filter(like="base_").equals(row.filter(like="base_"))


def test_short_observation_windows_do_not_invent_kinematics_or_future_detections():
    events, tracks = encounter()
    tracks = tracks[tracks.frame.between(36, 42)]
    result = extended_event_features(events, tracks, tracks).iloc[0]
    assert result.fit30_vanished_count == 0
    assert result.fit16_after_count == 0
    assert np.isnan(result.fit16_momentum_xy)
    assert np.isnan(result.follow_vanished_best)
    assert result.follow_vanished_possible == 0
    assert not np.isinf(result.to_numpy()).any()


def test_parallel_feature_blocks_match_serial_order_including_a_short_final_block():
    from threading import get_ident
    from ra3d._core.batch_features import trajectory_features

    proposal, tracks = encounter(continuation=True)
    units = Units()
    # Spread the synthetic proposals out so the scene-wide competitor search stays sparse.
    n = 4099
    x = np.arange(n) * 1000.0
    events = (
        proposal.iloc[np.zeros(n, dtype=int)]
        .reset_index(drop=True)
        .assign(
            x_um=x,
            x_um_raw=x + 4.0,
            y_um_raw=2001.0,
            z_um=1200.0,
            z_um_raw=1200.0,
            candidate_frame=39 + np.arange(n) % 4,
        )
    )
    opts = dict(directional=True, contact_timing=True)
    serial = extended_event_features(events, tracks, tracks, units, **opts)
    parallel = extended_event_features(events, tracks, tracks, units, workers=3, **opts)
    pd.testing.assert_frame_equal(serial, parallel, check_exact=True)

    inputs = events.iloc[np.arange(16387) % n].assign(
        xy_dist_um=15.0, effective_distance_um=23.0, z_dist_um=10.0
    )
    expected = trajectory_features(inputs, tracks, units, None)
    reports = []
    actual = trajectory_features(
        inputs, tracks, units, lambda update: reports.append((get_ident(), update["rows"])), workers=3
    )
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    assert reports == [(get_ident(), 16384), (get_ident(), len(inputs))]


def test_directional_features_reuse_existing_motion_and_apply_physical_units():
    proposals, tracks = encounter()
    proposals = proposals.assign(
        x_um=800.0, y_um=1600.0, z_um=1200.0, x_um_raw=810.0, y_um_raw=1570.0, z_um_raw=1200.0
    )
    units = Units(pixel_pitch_um=8, image_size_px=256)
    base = extended_event_features(proposals, tracks, tracks, units)
    result = extended_event_features(proposals, tracks, tracks, units, directional=True)
    assert result.shape == (1, 300) and result.columns.is_unique
    pd.testing.assert_frame_equal(result.iloc[:, :181], base, check_exact=True)
    row = result.iloc[0]
    assert row.side_distance == 800 and row.bottom_distance == 448
    assert row.prior_delta_x == 10 and row.prior_delta_y == -30
    for prefix in ["motion16_", "motion30_"]:
        assert row[prefix + "approach_x"] == pytest.approx(16.0)
        assert row[prefix + "center_offset_x"] == pytest.approx(0.0)
        assert row[prefix + "xyz_contact_time"] == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.parametrize("observations,queries", [(1, 4), (2, 2), (177, 62), (500, 200), (1, 65537)])
def test_continuation_search_matches_full_distances(observations, queries):
    from scipy.spatial.distance import cdist
    from ra3d.extended_motion import _continuation_distances

    rng = np.random.default_rng(2026)
    sample = rng.normal(size=(observations, 4))
    groups = 5 * np.arange(observations) + 9
    q = rng.normal(size=(queries, 4))
    q[-1, :] += 200
    # Include both excluded tracks among the nearest, including a tied neighbor.
    if observations > 1:
        sample[1] = sample[0] = q[0]
    a = rng.choice(groups, queries)
    b = rng.choice(groups, queries)
    a[0], b[0] = groups[0], groups[min(1, observations - 1)]
    d = cdist(q, sample)
    d[(groups == a[:, None]) | (groups == b[:, None])] = np.inf
    expected = np.minimum(100.0, d.min(axis=1))
    actual = _continuation_distances(sample, groups, q, a, b)
    np.testing.assert_array_equal(actual, expected)


def test_transition_reuses_raw_fits_and_does_not_fill_missing_time_windows():
    from ra3d.contact_timing import TIMING_FEATURES
    from ra3d.event_context import contextual_features

    proposals, tracks = encounter()
    proposals = proposals.assign(
        x_um=800.0, y_um=1600.0, z_um=1200.0, x_um_raw=810.0, y_um_raw=1570.0, z_um_raw=1200.0
    )
    units = Units(pixel_pitch_um=8, image_size_px=256)
    with pytest.raises(ValueError, match="signed motion"):
        extended_event_features(proposals, tracks, tracks, units, contact_timing=True)
    signed = extended_event_features(proposals, tracks, tracks, units, directional=True)
    timed = extended_event_features(proposals, tracks, tracks, units, directional=True, contact_timing=True)
    assert list(timed.columns[300:]) == TIMING_FEATURES
    pd.testing.assert_frame_equal(signed, timed.iloc[:, :300], check_exact=True)
    for span in (16, 30):
        assert timed[f"timing{span}_joint_best"].iloc[0] == 1
    corrected = proposals.reset_index(drop=True).assign(
        candidate_frame_before_refinement=40,
        x_um_before_refinement=800.0,
        y_um_before_refinement=1600.0,
        z_um_before_refinement=1200.0,
    )
    pd.testing.assert_frame_equal(
        contextual_features(corrected, timed, units, contact_timing=True),
        contextual_features(corrected, signed, units),
        check_exact=True,
    )
    with pytest.raises(ValueError, match="contact timing"):
        contextual_features(corrected, timed.iloc[:, :-1], units, contact_timing=True)
    sparse = tracks[tracks.frame.between(36, 42)]
    missing = extended_event_features(proposals, sparse, sparse, units, directional=True, contact_timing=True)
    assert missing.seen_pair_near_count.item() == 4
    assert missing.seen_parent_first_post.item() == 0
    assert missing.timing30_joint_mean.isna().all()
    assert missing.timing30_left.item() == -99 and missing.timing30_right.item() == 99
    assert not np.isinf(missing.to_numpy()).any()
