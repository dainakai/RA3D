"""Compare batched kernels with the published scalar trajectory definitions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ra3d._core.candidates import build_frame_indices, generate_candidate_pool
from ra3d._core.feature_primitives import summarize_diameter
from ra3d._core.features import add_derived_features, feature_frame
from ra3d._core.kinematics import analyze_row
from ra3d.config import GEOMETRY_COLUMNS, KEY_COLUMNS, STAGE1_FEATURES, STATIC_FEATURES, Units
from ra3d.features import generate_candidates, static_features
from ra3d.tracks import materialize_tracks, trajectory_objects
from ra3d.workflow import _geometry_tracks


def sample():
    rng = np.random.default_rng(8825)
    rows = []
    for i, end in enumerate([19, 27, 34, 51, 88, 89, 92, 93, 106, 155]):
        for f in np.arange(end + 1):
            if rng.random() < 0.17:
                continue
            rows.append(
                (
                    2000001 * (i + 1),
                    f,
                    2 + i + 0.3 * f,
                    9 - i + 0.9 * f,
                    31 + i - 0.06 * f,
                    1 + rng.random(),
                    rng.normal(),
                )
            )
    t = pd.DataFrame(rows, columns=["track_id", "frame", "x", "y", "z", "diameter_px", "vx"])
    t.loc[4, "vx"] = np.nan
    return t


@pytest.mark.parametrize("units", [Units(), Units(pixel_pitch_um=6.5, slice_spacing_um=47.5)])
def test_candidate_and_feature_values_match_scalar_windows(tmp_path, units):
    tracks = sample()
    objects, table = trajectory_objects(tracks)
    args = units.candidate_parameters()
    reference = pd.DataFrame(
        generate_candidate_pool(objects, table, build_frame_indices(table, args), args, 2000)
    )
    reference = add_derived_features(reference)
    wide = generate_candidates(tracks, units)
    pd.testing.assert_frame_equal(wide[KEY_COLUMNS], reference[KEY_COLUMNS])
    pd.testing.assert_frame_equal(
        wide, reference, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-9
    )
    subset = wide.iloc[::23].reset_index(drop=True)
    files = materialize_tracks(tracks, tmp_path / "tracks")
    result = static_features(subset, tracks, units=units)
    cache = {}
    scalar = []
    for _, row in subset.iterrows():
        diam = summarize_diameter(
            tracks[tracks.track_id == row.vanished_track_id],
            tracks[tracks.track_id == row.survivor_track_id],
            int(row.candidate_frame),
            pixel_pitch_um=units.pixel_pitch_um,
            pre_gap_frames=2,
            pre_window_frames=10,
            post_window_frames=20,
        )
        kin = analyze_row(
            row,
            track_dir=files,
            track_cache=cache,
            pre_frames=10,
            dx_um=units.pixel_pitch_um,
            dz_um=units.slice_spacing_um,
        )
        scalar.append({**dict(row), **diam, **kin})
    expected = add_derived_features(pd.DataFrame(scalar))
    for name in STATIC_FEATURES:
        np.testing.assert_allclose(
            result[name], expected[name], rtol=1e-9, atol=1e-8, equal_nan=True, err_msg=name
        )


@pytest.mark.parametrize("screen_only", [False, True])
def test_static_features_own_their_rows_and_refresh_stale_measurements(screen_only):
    tracks = sample()
    original = tracks.copy(deep=True)
    candidates = generate_candidates(tracks, screen_only=screen_only).iloc[3::11].copy()
    assert not candidates.empty
    expected = static_features(candidates, tracks)
    # Rows from an earlier fit can already contain these columns.
    candidates["post_diameter_n"] = -1
    candidates["xy_gate_ratio_400"] = -1.0
    candidates["same7_and_diameter_under_0p90"] = -1.0
    saved = candidates.copy(deep=True)
    result = static_features(candidates, tracks)
    pd.testing.assert_frame_equal(result[expected.columns], expected, check_exact=True)
    pd.testing.assert_frame_equal(candidates, saved, check_exact=True)
    result.loc[0, ["x_um", "xy_gate_ratio_400", "post_diameter_n"]] = -10
    candidates.iloc[-1, candidates.columns.get_loc("z_um")] = -500
    assert result.z_um.iloc[-1] == expected.z_um.iloc[-1]
    pd.testing.assert_frame_equal(candidates.iloc[:-1], saved.iloc[:-1], check_exact=True)
    pd.testing.assert_frame_equal(tracks, original, check_exact=True)


def test_derived_features_copy_by_default_and_can_fill_a_new_table():
    source = pd.DataFrame({"xy_dist_um": [1.0, 2.0], "same_ge7": [20.0, 30.0]}, index=[7, 3])
    saved = source.copy(deep=True)
    expected = add_derived_features(source)
    pd.testing.assert_frame_equal(source, saved, check_exact=True)
    fresh = source.copy()
    actual = add_derived_features(fresh, copy=False)
    assert actual is fresh
    pd.testing.assert_frame_equal(fresh, expected, check_exact=True)
    expected.loc[7, "xy_dist_um"] = -1.0
    pd.testing.assert_frame_equal(source, saved, check_exact=True)


def test_sparse_scene_retains_schema():
    t = pd.DataFrame(
        {"track_id": [1, 1, 2, 2, 3], "frame": [0, 1, 1, 18, 20], "x": 5, "y": 1, "z": 10, "diameter_px": 1}
    )
    pool = generate_candidates(t)
    assert len(pool) == 1
    static = static_features(pool, t)
    assert set(STATIC_FEATURES) <= set(static)
    assert static.pre_kin_both_count.iloc[0] == 0
    assert static.pre_xy_slope_um_frame.isna().all()
    assert static.post_diameter_n.iloc[0] == 1
    assert static.pre_diameter_survivor_n.iloc[0] == 0
    empty = generate_candidates(t.iloc[:2])
    assert empty.empty and static_features(empty, t).empty


def test_motion_windows_keep_true_time_gaps_and_adjacent_pairs_after_compaction():
    # The two tracks share six samples in ten frames. Only one distance
    # increases, in both the full window and the tail of four observations.
    frames = np.array([2, 3, 5, 8, 9, 11])
    separation = np.array([4.0, 2.0, 1.0, 3.0, 2.0, 2.0])
    tracks = pd.concat(
        [
            pd.DataFrame({"track_id": 1, "frame": frames, "x": separation}),
            pd.DataFrame({"track_id": 2, "frame": np.arange(30), "x": 0.0}),
        ],
        ignore_index=True,
    ).assign(y=1.0, z=2.0, diameter_px=1.0)
    units = Units(pixel_pitch_um=1.0)
    screen = generate_candidates(tracks, units, screen_only=True)
    row = static_features(screen[screen.candidate_frame == 12], tracks, units=units).iloc[0]
    assert row.pre_kin_both_count == 6 and row.pre_kin_span_frames == 9
    for axis in ("xy", "eff"):
        for window, start in (("", 0), ("tail_", -4)):
            prefix = f"pre_{axis}_{window}"
            t, d = frames[start:], separation[start:]
            slope = ((t - t.mean()) * (d - d.mean())).sum() / ((t - t.mean()) ** 2).sum()
            assert row[prefix + "slope_um_frame"] == pytest.approx(slope)
            assert row[prefix + "increase_fraction"] == 1 / (len(t) - 1)


def test_screening_matches_scalar_tree_order_across_frame_blocks_and_empty_frames():
    # Include exact gate hits, duplicate coordinates, missing frames and an unsorted input.
    rows = []
    for k in range(14):
        f = k * 35 + 13
        rows.extend([(20 + k, f - 1, 0.0), (20 + k, f, 0.0)])
    for k in range(18):
        x = 150.0 if k % 2 else 12.0
        rows.extend((600 + k, f, x) for f in range(0, 505, 5))
    tracks = pd.DataFrame(rows, columns=["track_id", "frame", "x"]).assign(y=5.0, z=8.0, diameter_px=1.5)
    objects, table = trajectory_objects(tracks)
    args = Units().candidate_parameters()
    full = pd.DataFrame(generate_candidate_pool(objects, table, build_frame_indices(table, args), args, 2000))
    assert full.candidate_frame.max() > 256 and full.xy_dist_um.eq(1500).any()
    scrambled = tracks.sample(frac=1, random_state=73)
    compact = generate_candidates(scrambled, screen_only=True)
    expected = KEY_COLUMNS + GEOMETRY_COLUMNS + ["vanished_end_frame"] + STAGE1_FEATURES
    assert compact.columns.tolist() == expected
    pd.testing.assert_frame_equal(compact[KEY_COLUMNS], full[KEY_COLUMNS], check_exact=True)
    pd.testing.assert_frame_equal(compact, generate_candidates(scrambled)[expected], check_exact=True)
    # Screening can retain views of generated arrays, but may never alias the input.
    before = scrambled.copy()
    compact.loc[0, ["vanished_track_id", "x_um", "vanished_diameter_um"]] = -1
    pd.testing.assert_frame_equal(scrambled, before, check_exact=True)
    empty = generate_candidates(tracks.iloc[:2], screen_only=True)
    assert empty.empty and empty.columns.tolist() == expected


def test_screen_matrices_preserve_numeric_values_and_source_infinities():
    from ra3d.track_model import _screen_matrix

    tracks = sample()
    wide = generate_candidates(tracks, screen_only=True)
    static = static_features(wide.iloc[::8], tracks)
    for frame, names in [(wide, STAGE1_FEATURES), (static, STATIC_FEATURES)]:
        frame = frame.copy()
        frame.loc[frame.index[:3], "vertical_time_to_catch_frame"] = [np.inf, -np.inf, np.nan]
        snapshot = frame.copy()
        result = _screen_matrix(frame, names)
        expected = feature_frame(frame, names)
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy(dtype=float))
        assert list(result) == names and result.index.equals(frame.index)
        pd.testing.assert_frame_equal(frame, snapshot, check_exact=True)


def test_reject_mixed_track_membership(tmp_path):
    table = sample()
    path = Path(tmp_path) / "raw.parquet"
    table.assign(x=0).to_parquet(path, index=False)
    assert _geometry_tracks(table, path).x.eq(0).all()
    table.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="track_id"):
        _geometry_tracks(table, path)
    assert _geometry_tracks(table, None) is table


def test_ordered_observation_fast_path_keeps_strict_keys_and_sorts_unsigned_data():
    from ra3d._core.windows import TrackIndex, ordered_observations
    from ra3d.tracks import _validate_tracks

    table = sample().astype({"frame": "uint32", "track_id": "uint64"})
    assert ordered_observations(table) is table
    scrambled = table.sample(frac=1, random_state=84)
    pd.testing.assert_frame_equal(_validate_tracks(scrambled), table.reset_index(drop=True))
    sorted_index, shuffled_index = TrackIndex(table), TrackIndex(scrambled)
    for key in ("frames", "ids", "starts", "ends", "sizes", "points", "groups"):
        np.testing.assert_array_equal(getattr(sorted_index, key), getattr(shuffled_index, key))
    for duplicate in (pd.concat([table.iloc[:1], table]), pd.concat([scrambled, table.iloc[-1:]])):
        with pytest.raises(ValueError, match="duplicate"):
            TrackIndex(duplicate)
        with pytest.raises(ValueError, match="duplicate"):
            _validate_tracks(duplicate)


def test_distinct_median_windows_match_pair_sort_across_gaps_and_negative_start_times():
    from ra3d._core.windows import TrackIndex

    rows = sample()
    index = TrackIndex(rows.assign(frame=rows.frame - 95))
    rng = np.random.default_rng(572)
    groups = rng.integers(0, len(index.ids), size=10000)
    frames = rng.choice(index.frames, size=len(groups))
    unique, inverse = np.unique(np.column_stack([groups, frames]), axis=0, return_inverse=True)
    g, f, restore = index.unique_windows(groups, frames)
    np.testing.assert_array_equal(np.column_stack([g, f]), unique)
    np.testing.assert_array_equal(restore, inverse.ravel())
    for outside in [index.frames.min() - 1, index.frames.max() + 1]:
        with pytest.raises(ValueError, match="within this recording"):
            index.unique_windows(groups[:1], np.array([outside]))
