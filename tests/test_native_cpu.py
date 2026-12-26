"""Check the optional compiled boundary and compare searches with the portable implementation."""

from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from ra3d._core.windows import TrackIndex
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.triplets import _indexed_features, _neighbors

pytestmark = pytest.mark.skipif(find_spec("ra3d._native") is None, reason="Optional CPU extension")


@pytest.mark.parametrize("width", [2, 3])
def test_polynomial_systems_accumulate_in_input_order_and_check_lengths(width):
    from ra3d import _native

    n = np.array([1, 2, 3, 104], dtype=np.longlong)
    group = np.repeat(np.arange(len(n)), n)
    rng = np.random.default_rng(551)
    powers = np.stack([np.linspace(0, 1, len(group)) ** k for k in range(width)])
    weights = np.exp(rng.uniform(-10, 10, len(group)))
    z = rng.normal(size=len(group))
    buf = _native.polynomial_systems(n, powers, weights, z)
    result = np.frombuffer(buf, dtype=np.float64).reshape(len(n), width, width + 1)
    for j in range(width):
        np.testing.assert_array_equal(result[:, j, -1], np.bincount(group, weights * powers[j] * z))
        for k in range(j, width):
            expected = np.bincount(group, weights * powers[j] * powers[k])
            np.testing.assert_array_equal(result[:, j, k], expected)
            np.testing.assert_array_equal(result[:, k, j], expected)
    for bad in (n[:-1], n * 0, -n, n + 1, n[:0], n.astype(np.int32), n.reshape(2, 2)):
        with pytest.raises(ValueError):
            _native.polynomial_systems(bad, powers, weights, z)
    for bad in (powers[0], powers[:1], powers[:, :0], np.vstack([powers] * 2), powers.astype(np.float32)):
        with pytest.raises(ValueError):
            _native.polynomial_systems(n, bad, weights, z)
    with pytest.raises(ValueError):
        _native.polynomial_systems(n, powers, weights[:-1], z)
    with pytest.raises(ValueError):
        _native.polynomial_systems(n, powers, weights, z[:, None])


@pytest.mark.parametrize("size", [0, 1, 7, 40000])
def test_triplet_points_keep_exact_coordinates_and_changes_across_gaps(size):
    from types import SimpleNamespace

    from ra3d.native_cpu import triplet_points
    from ra3d.triplets import LAGS, _changes

    rng = np.random.default_rng(98)
    frames = np.cumsum(1 + (rng.random(size) < 0.02))
    groups = np.arange(size) // 31
    xyz = rng.normal(size=(size, 3))
    diameter = rng.choice([19.99, 20.0, 25.0, np.nextafter(25.0, np.inf)], size=size)
    valid = np.flatnonzero(diameter >= 20)
    coords, changes = triplet_points(frames, groups, diameter, valid, xyz, LAGS, 2.0, 1800.0, 3000.0, 5.0)
    expected = np.column_stack([frames[valid] * 2.0, xyz[valid] / [1800.0, 1800.0, 3000.0]])
    np.testing.assert_array_equal(coords.view(np.uint64), expected.view(np.uint64))
    index = SimpleNamespace(frames=frames, groups=groups)
    np.testing.assert_array_equal(changes, _changes(index, diameter))


def test_triplet_points_check_indices_lags_shapes_and_scales():
    from ra3d import _native

    n = np.arange(4, dtype=np.longlong)
    v = np.ones(len(n))
    args = [n, n, v, n, v, v, v, (1, 3, 7, 11), 2.0, 1800.0, 3000.0, 5.0]
    for key, bad in [
        (0, n[:, None]),
        (1, n[:-1]),
        (2, v.astype(np.float32)),
        (3, n + 1),
        (3, n - 1),
        (3, n[[1, 0]]),
        (3, n[[0, 0]]),
        (3, n[[0, 1, 2, 3, 0]]),
        (4, v[:-1]),
        (7, (0, 3, 7, 11)),
        (7, (1, -1, 7, 11)),
        (9, 0.0),
        (10, np.nan),
        (11, -0.5),
    ]:
        with pytest.raises(ValueError):
            _native.triplet_points(*args[:key], bad, *args[key + 1 :])


@pytest.mark.parametrize("lag", [1, 3, 7, 11])
def test_native_triplet_features_match_all_columns_at_gaps_and_large_frames(lag):
    from ra3d.native_cpu import triplet_feature_builder
    from ra3d.triplets import _features

    rng = np.random.default_rng(432)
    i = np.arange(257)
    tracks = pd.DataFrame(
        dict(
            frame=2**54 + i % 43 + (i % 43 >= 17),
            track_id=i // 43,
            x=rng.random(len(i)) * 1024,
            y=rng.random(len(i)) * 1024,
            z=rng.normal(size=len(i)) * 100,
            diameter_px=rng.uniform(3, 20, len(i)),
        )
    )
    index = TrackIndex(tracks)
    xyz = index.points * [10, 10, 100]
    xyz[:2] = [[-0.0, 0.0, 0.0], [0.0, -0.0, 0.0]]
    diameter = index.diameter * 10
    fill = triplet_feature_builder(index, xyz, diameter)
    # Include partial 64-row tiles, strided input and opposite ends of the recording.
    a = np.repeat(i, 2)[::2]
    b = np.roll(i, 43)
    c = np.roll(i, -lag)
    c[::3] = np.roll(b, -lag)[::3]
    expected = _features(index, xyz, diameter, a, b, c, lag, 10240.0)
    matrix = np.stack(tuple(expected.values())).astype(np.float32)
    assert matrix.shape == (115, 257)
    result = np.zeros((115, 514), dtype=np.float32)
    fill(result[:, ::2], a, b, c, lag, 10240.0)
    np.testing.assert_array_equal(result[:, ::2].view(np.uint32), matrix.view(np.uint32))
    assert not result[:, 1::2].any()


def test_triplet_feature_inputs_reject_invalid_track_bounds_and_indices():
    from ra3d import _native

    i = np.arange(3, dtype=np.longlong)
    f = np.ones(3)
    obs = (i, i, i, i, f, f, f, f)
    args = [obs, i, i, i, f, f, 1, 10240.0]
    assert len(_native.triplet_features(*args)) == 115 * 3 * 4
    for key, bad in [(1, i - 1), (2, i + 1), (3, i + 1), (4, f[:2]), (5, f.astype(np.float32)), (6, 0)]:
        with pytest.raises(ValueError):
            _native.triplet_features(*args[:key], bad, *args[key + 1 :])
    for key, bad in [(1, i - 1), (1, i + 1), (2, i + 1), (2, i - 1), (3, i + 1), (3, i - 1)]:
        with pytest.raises(ValueError):
            _native.triplet_features((*obs[:key], bad, *obs[key + 1 :]), *args[1:])


@pytest.mark.parametrize("older_grid", [False, True])
def test_dense_sparse_and_empty_triplet_searches_agree(monkeypatch, older_grid):
    if older_grid:
        from ra3d import _native

        monkeypatch.delattr(_native, "parent_pairs")
        monkeypatch.delattr(_native, "triplet_points")
        monkeypatch.delattr(_native, "triplet_features")
    parents = pd.DataFrame(
        dict(track_id=np.arange(11), frame=-1, x=50.0 + np.arange(11), y=70.0, z=3.0, diameter_px=12.0)
    )
    children = pd.DataFrame(
        dict(track_id=np.arange(100, 110), frame=0, x=55.0, y=70.0, z=3.0, diameter_px=np.cbrt(2) * 12.0)
    )
    dense = pd.concat([parents, children], ignore_index=True)
    sparse = pd.concat([dense, parents.assign(frame=2_000_000)], ignore_index=True)
    for table, size, engine in [
        (dense, 550, "native"),
        (dense.assign(diameter_px=1.0), 0, "scipy"),
        (sparse, 550, "scipy"),
    ]:
        args = TrackIndex(table), DepthCalibration(74900, 74900), Units()
        audit = {}
        ref, features = _indexed_features(*args)
        rows, actual = _indexed_features(*args, native_search=audit)
        assert len(rows) == size
        assert audit == {"neighbor_search": engine}
        pd.testing.assert_frame_equal(rows, ref, check_exact=True)
        pd.testing.assert_frame_equal(actual, features, check_exact=True)


@pytest.mark.parametrize("workers", [1, 4])
def test_frame_depth_grid_matches_scipy_across_cell_edges_and_row_blocks(workers):
    from ra3d.native_cpu import build_grid

    rng = np.random.default_rng(404)
    points = rng.uniform(-4, 4, size=(2700, 4))
    points[:, 0] = rng.integers(0, 60, len(points)) * 2
    points[0] = [0, 0, 0, -4.0]
    points[1] = [2, 0, 0, 4.0]
    query = rng.uniform(-5, 5, (32817, 4))
    query[:, 0] = rng.integers(-1, 61, len(query)) * 2
    query[:5] = [[0, 0, 0, -5], [2, 0, 0, 5], [0, 0, 0, -2.99], [2, 0, 0, 3], [0, 0, 1, -4]]
    grid = build_grid(points)
    assert grid is not None

    def sorted_hits(tree, radius):
        a, b = _neighbors(tree, query, radius, workers)
        return np.column_stack((a, b))[np.lexsort((b, a))]

    for radius in (1.0, 0.85, 0.51):
        np.testing.assert_array_equal(sorted_hits(grid, radius), sorted_hits(cKDTree(points), radius))


def test_grid_rejects_invalid_buffers_and_query_ranges():
    from ra3d import _native

    points = np.zeros((3, 4))
    grid = _native.build_grid(points)
    assert _native.build_grid(points[:0]) is None
    assert _native.build_grid(points + 1) is None
    assert _native.build_grid(points + np.nan) is None
    assert _native.query_grid(grid, points[:0], 1.0, 0, 0) == b""
    for bad in (
        points.astype(points.dtype.newbyteorder("S")),
        points.astype("f"),
        points[:, :2].copy(),
        points[::-1],
    ):
        with pytest.raises((ValueError, BufferError)):
            _native.build_grid(bad)
    for radius, start, stop in [(1.01, 0, 3), (np.nan, 0, 3), (1, -1, 2), (1, 2, 1), (1, 0, 4)]:
        with pytest.raises(ValueError):
            _native.query_grid(grid, points, radius, start, stop)
    with pytest.raises(ValueError):
        _native.query_grid(grid, points + 1, 1.0, 0, 3)


def test_native_parent_pairs_keep_one_sided_matches_and_cross_block_ties():
    from ra3d.native_cpu import build_grid, parent_pairs

    rng = np.random.default_rng(1087)
    size = 32779
    points = rng.uniform(-4, 4, size=(size, 4))
    points[:, 0] = rng.integers(1, 1500, size) * 2
    flags = rng.integers(0, 16, size, dtype=np.uint8)
    flags[::2] = 0
    # The last query worker sees a marked point coincident with row 1
    # plus an unmoving, unmarked neighbor just inside the search margin.
    points[[0, 1, 2, -1]] = [[0, 1 + 5e-11, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    flags[[0, 1, 2, -1]] = [0, 8, 0, 1]
    radius = 1.0 + 1e-10
    grid = build_grid(points)
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    pairs = pairs[np.any(flags[pairs], axis=1)]
    expected = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    assert len(pairs[pairs[:, 0] <= 2]) == 5
    flags.setflags(write=False)
    original = parent_pairs(grid, points, flags, radius, 1)
    for workers in (1, 4):
        left, right = parent_pairs(grid, points, flags, radius, workers)
        np.testing.assert_array_equal([left, right], original)
        assert np.all(left < right)
        actual = np.column_stack((left, right))[np.lexsort((right, left))]
        np.testing.assert_array_equal(actual, expected)
    assert parent_pairs(grid, points, np.zeros_like(flags), radius, 4).shape == (2, 0)


def test_native_parent_pairs_reject_incomplete_grid_and_incompatible_marks():
    from ra3d import _native, native_cpu

    points = np.zeros((8, 4))
    grid = native_cpu.build_grid(points)
    flags = np.ones(len(points), dtype=np.uint8)
    for bad in (flags[:-1], flags[:, None], flags.astype(np.int32), flags[::-1]):
        with pytest.raises((ValueError, BufferError)):
            _native.parent_pairs(grid, points, 1.0, 0, len(points), bad)
    with pytest.raises(ValueError, match="entire grid"):
        _native.parent_pairs(grid, points[:4], 1.0, 0, 4, flags[:4])
    with pytest.raises(ValueError, match="row range"):
        _native.parent_pairs(grid, points, 1.0, -1, 4, flags)


@pytest.mark.parametrize("workers", [1, 4])
def test_frame_search_matches_unsorted_tree_order_at_boundaries_and_across_blocks(workers):
    from ra3d._core.batch_candidates import _tree_hits
    from ra3d.native_cpu import frame_hits

    rng = np.random.default_rng(107)
    # More than one leaf per frame, irregular timestamps and queries on both sides of the clip.
    frames = 2**55 + np.repeat(np.arange(0, 512, 2), 64)
    xyz = rng.normal(size=(len(frames), 3))
    xyz[:6] = [[0, 0, 0], [1, 0, 0], [1 + 1e-12, 0, 0], [0, 0.6, 0.8], [0, 0, 0], [0, 0, -1]]
    velocity = rng.normal(size=xyz.shape) * 0.05
    ends = np.r_[0, rng.integers(len(frames), size=5500)]
    args = frames, xyz, velocity, ends, np.arange(-12, 13), np.ones(3)
    expected = _tree_hits(*args)
    actual = frame_hits(*args, workers)
    assert actual is not None
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    group = actual[1][actual[0] == 0]
    assert {0, 1, 3, 4, 5}.issubset(group)
    assert 2 not in group


def test_frame_search_falls_back_for_sparse_dense_small_and_older_builds(monkeypatch):
    from ra3d import _native
    from ra3d.native_cpu import frame_hits

    points = np.zeros((2048, 3))
    frames = np.arange(len(points))
    ends = np.arange(400)

    def search(keys, indices):
        return frame_hits(keys, points, points, indices, np.arange(-12, 13), np.ones(3), 2)

    assert search(frames, ends[:2]) is None
    assert search(frames * 10000, ends) is None
    assert search(frames * 0, ends) is None
    assert search(frames, ends) is not None
    monkeypatch.delattr(_native, "frame_neighbors")
    assert search(frames, ends) is None


def test_frame_search_checks_types_bounds_and_contiguous_buffers():
    from ra3d import _native

    points = np.zeros((5, 3))
    xy = np.zeros((2, 3))
    bounds = np.array([[1, 3], [5, 5]], dtype=np.int32)
    args = [points, xy, bounds, 0, 2]
    pairs = np.frombuffer(_native.frame_neighbors(*args), dtype=np.int32).reshape(-1, 2)
    np.testing.assert_array_equal(pairs, [[0, 1], [0, 2]])
    assert _native.frame_neighbors(points, xy, bounds, 1, 2) == b""
    for idx, value in [
        (0, points.astype(np.float32)),
        (0, points[:, ::-1]),
        (1, xy[:, :2].copy()),
        (2, bounds[:1]),
        (2, bounds.astype(np.int64)),
        (2, bounds - 2),
        (2, bounds + 1),
        (2, bounds[:, ::-1].copy()),
        (3, -1),
        (3, 3),
        (4, 3),
    ]:
        with pytest.raises((ValueError, BufferError)):
            _native.frame_neighbors(*args[:idx], value, *args[idx + 1 :])


@pytest.mark.parametrize("size", [2, 29, 1024, 1025])
def test_continuation_exact_including_missing_frames_exclusions_and_dense_fallback(size):
    from ra3d.extended_motion import _search_frames
    from ra3d.native_cpu import continuation_distances

    rng = np.random.default_rng(908)
    start = 2**55
    tracks = pd.DataFrame(
        dict(
            track_id=2**57 + 3 * np.arange(size),
            frame=np.full(size, start + 2),
            x=rng.normal(size=size),
            y=rng.normal(size=size),
            z=rng.normal(size=size),
            diameter_px=rng.uniform(1.5, 8.0, size),
        )
    )
    # The first frame contains only the two excluded parents. The next is absent.
    tracks = pd.concat([tracks, tracks.iloc[:2].assign(frame=start)], ignore_index=True)
    tracks = tracks.sample(frac=1, random_state=91)
    index = TrackIndex(tracks, native_motion=True)
    units = Units(pixel_pitch_um=7.3, slice_spacing_um=113.1)
    scale = np.array([45.0, 45.0, 230.0, 9.0])
    probes = np.r_[start + np.array([0, 1, -1, 3]), np.full(125, start + 2)]
    queries = rng.normal(size=(len(probes) * 2, 4))
    queries[8, 1] = np.nan
    queries[9, 3] = np.inf
    queries[10, 1] = 1100.0
    excluded = np.tile([0, 1], (len(probes), 1))
    args = (units, scale, probes, queries, excluded)
    expected = _search_frames(TrackIndex(tracks), *args)
    assert np.all(expected[:2] == 100) and np.isnan(expected[2:10]).all()
    assert expected[10] == 100
    raw = continuation_distances(index, *args)
    if size > 1024:
        assert raw is None
    else:
        np.testing.assert_array_equal(raw, expected)
    np.testing.assert_array_equal(_search_frames(index, *args), expected)


def test_continuation_old_build_and_sparse_frames(monkeypatch):
    from ra3d import _native
    from ra3d.extended_motion import _search_frames
    from ra3d.native_cpu import continuation_distances

    tracks = pd.DataFrame(dict(track_id=[1, 2], frame=[0, 1000], x=1.0, y=2.0, z=3.0, diameter_px=4.0))
    args = (Units(), np.ones(4), np.array([0]), np.zeros((2, 4)), np.array([[0, 1]]))
    sparse = TrackIndex(tracks, native_motion=True)
    assert continuation_distances(sparse, *args) is None
    np.testing.assert_array_equal(_search_frames(sparse, *args), [100.0, 100.0])
    monkeypatch.delattr(_native, "continuation")
    short = TrackIndex(tracks.assign(frame=0), native_motion=True)
    assert continuation_distances(short, *args) is None
    np.testing.assert_array_equal(_search_frames(short, *args), [100.0, 100.0])


def test_continuation_rejects_malformed_arrays_and_ranges():
    from ra3d import _native

    args = [
        np.zeros((3, 3)),
        np.ones(3),
        np.zeros(3, dtype=np.int32),
        np.arange(3, dtype=np.int32),
        np.zeros((1, 4)),
        np.array([[0, 0, 1]], dtype=np.int32),
        np.ones(4),
        1,
        10.0,
        100.0,
    ]
    np.testing.assert_array_equal(np.frombuffer(_native.continuation(*args)), [10.0])
    for i, bad in [
        (0, np.zeros((3, 2))),
        (1, np.ones(2)),
        (2, np.array([0, 1, 0], dtype=np.int32)),
        (2, np.array([0, 0, -1], dtype=np.int32)),
        (3, np.arange(3, dtype=np.int64)),
        (4, np.zeros((2, 4))),
        (5, np.zeros((1, 2), dtype=np.int32)),
        (6, np.array([1.0, 1.0, np.nan, 0.0])),
        (7, 0),
        (7, 2_000_001),
        (8, -1.0),
        (9, np.inf),
    ]:
        with pytest.raises(ValueError):
            _native.continuation(*args[:i], bad, *args[i + 1 :])


def test_only_compact_screen_uses_frame_search_and_keeps_exact_candidate_keys(monkeypatch):
    from ra3d import native_cpu
    from ra3d.features import generate_candidates

    rng = np.random.default_rng(450)
    ids = np.repeat(np.arange(400), 8)
    frames = ids // 20 + np.tile(np.arange(8), 400)
    data = pd.DataFrame(
        dict(
            track_id=ids + 2**55,
            frame=frames + 2**55,
            x=rng.normal(500, 200, len(ids)),
            y=rng.normal(500, 200, len(ids)),
            z=rng.normal(500, 180, len(ids)),
            diameter_px=17.0,
        )
    )
    tail = data.iloc[-2:].assign(frame=[2**55 + 200, 2**55 + 201])
    data = pd.concat([data, tail], ignore_index=True).sample(frac=1, random_state=87)
    calls = []
    real_search = native_cpu.frame_hits

    def checked(*args):
        pairs = real_search(*args)
        assert pairs is not None
        calls.append(len(pairs[0]))
        return pairs

    monkeypatch.setattr(native_cpu, "frame_hits", checked)
    expected = generate_candidates(data, screen_only=True)
    assert not expected.empty and not calls
    full = generate_candidates(data, native_workers=2)
    assert not calls
    actual = generate_candidates(data, screen_only=True, native_workers=2)
    assert len(calls) == 1 and calls[0] > len(actual)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(actual, full[list(actual)], check_exact=True)


def test_tree_rejects_invalid_buffers_and_out_of_range_indices():
    from ra3d import _native

    rows = np.ones((2, 3), dtype=np.float64)
    nodes = np.zeros((1, 64), dtype=np.int32)
    values = np.ones((1, 64))
    depths = np.array([0], dtype=np.int32)
    args = [rows, nodes, values, values, depths, -0.25, 0, 3]
    np.testing.assert_array_equal(np.frombuffer(_native.score(*args), dtype=np.float64), [0.75] * 3)
    for index, bad in [
        (0, rows.astype(np.int64)),
        (0, rows.T),
        (0, np.ones((1025, 3))),
        (1, nodes + (2 << 12)),
        (1, nodes + (1 << 20)),
        (1, nodes + (1 << 23)),
        (1, nodes - 1),
        (2, values.copy().reshape(4, 16)),
        (3, values.astype(np.float32)),
        (4, depths + 64),
        (6, -1),
        (7, 4),
    ]:
        with pytest.raises((ValueError, BufferError)):
            _native.score(*args[:index], bad, *args[index + 1 :])


def test_parallel_triplet_rows_preserve_global_competition_and_motion_order(monkeypatch):
    from ra3d import triplets, triplet_motion

    # Force multiple partial blocks, including different lags for the same child.
    monkeypatch.setattr(triplets, "_SEARCH_BLOCK", 419)
    monkeypatch.setattr(triplets, "_FEATURE_BLOCK", 407)
    monkeypatch.setattr(triplet_motion, "_FIT_BLOCK", 391)
    k = np.arange(1111)
    samples = []
    for track, x, size, times in [
        (1, 30.0, 10.0, [-8, -7, -6, -3, -2, -1]),
        (2, 42.0, 14.0, [-8, -7, -6, -3, -2, -1]),
        (3, 39.0, np.cbrt(10**3 + 14**3), [0, 2, 3, 6, 7, 8]),
    ]:
        for time in times:
            samples.append(
                pd.DataFrame(
                    dict(
                        track_id=3 * k + track,
                        frame=60 * k + time,
                        x=x + k % 11 + time * 0.2,
                        y=80.0 + time * 0.1,
                        z=3.0 + (k % 7) * time,
                        diameter_px=size,
                    )
                )
            )
    tracks = pd.concat(samples, ignore_index=True)
    idx, planes, units = TrackIndex(tracks), DepthCalibration(74900, 74900), Units()
    rows, x = _indexed_features(idx, planes, units)
    p, y = _indexed_features(idx, planes, units, workers=4, native_search={})
    pd.testing.assert_frame_equal(rows, p, check_exact=True)
    pd.testing.assert_frame_equal(x, y, check_exact=True)
    scores = np.where(rows.candidate_frame % 60 == 0, 0.8 - 0.01 * x.lag, 0.0)
    args = (p, y, scores, idx, planes, units)
    original = []
    children, expected = triplet_motion.verification_features(*args, position_fits=original)
    assert len(children) > 1024 and expected.q_count.gt(1).any()
    for paths in (None, []):
        actual, features = triplet_motion.verification_features(*args, position_fits=paths, workers=4)
        pd.testing.assert_frame_equal(actual, children, check_exact=True)
        pd.testing.assert_frame_equal(features, expected, check_exact=True)
        if paths is not None:
            for pair, ref in zip(paths, original, strict=True):
                for pos, before in zip(pair, ref, strict=True):
                    np.testing.assert_array_equal(pos, before, strict=True)


@pytest.mark.parametrize(
    "span", [(-32, -1), (-30, -6), (-16, -3), (6, 30), (-12, -2), (5, 26), (0, 0), (0, 9)]
)
def test_native_motion_lines_match_numpy_with_irregular_samples_and_outliers(span):
    from ra3d.extended_motion import _line_fit

    rng = np.random.default_rng(321)
    obs = np.arange(850)
    raw = pd.DataFrame(
        dict(
            track_id=(obs // 85) * 201 + 9,
            frame=obs % 85 + 2**47,
            x=rng.normal(size=len(obs)),
            y=rng.random(len(obs)) * 1000,
            z=(obs % 37).astype(float),
            diameter_px=rng.uniform(2, 21, len(obs)),
        )
    )
    raw.loc[obs % 13 == 0, "x"] += 75.125
    raw.loc[obs % 9 == 0, "z"] -= 123.0
    sparse = raw.iloc[(obs < 85) | (obs % 5 != 1)]
    portable = TrackIndex(sparse)
    native = TrackIndex(sparse, native_motion=True)
    assert native.motion_fit is not None
    scale = np.array([3.753, 3.753, 92.345])
    groups = rng.integers(0, len(native.ids), size=971)
    times = rng.integers(-35, 120, size=len(groups)) + 2**47
    for count in (0, len(times)):
        expected, measured = {}, {}
        args = groups[:count], times[:count], *span, scale, "case"
        a = _line_fit(portable, *args, expected)
        b = _line_fit(native, *args, measured)
        assert list(expected) == list(measured)
        for x, y in zip([*a, *expected.values()], [*b, *measured.values()], strict=True):
            np.testing.assert_array_equal(x, y, strict=True)


def test_native_motion_window_checks_before_indexing_and_supports_older_builds(monkeypatch):
    from ra3d import _native
    from ra3d.native_cpu import motion_fitter

    f = np.array([10, 11, 12, 13], dtype=np.longlong)
    xyz = np.ones((4, 3), float)
    d = np.ones(4, float)

    def fit(a=0, b=4, lo=-2, width=4, step=100.0):
        return _native.motion_lines(
            f,
            xyz,
            d,
            np.array([a], dtype=np.longlong),
            np.array([b], dtype=np.longlong),
            f[:1],
            lo,
            width,
            10.0,
            step,
        )

    assert len(fit()) == 13 * 8
    for kwargs in [dict(a=-1), dict(b=5), dict(a=2, b=1), dict(width=33), dict(width=0), dict(step=np.nan)]:
        with pytest.raises(ValueError, match="Motion row range|Invalid motion"):
            fit(**kwargs)
    f[2] = f[1]
    with pytest.raises(ValueError, match="strictly increasing"):
        fit()
    monkeypatch.delattr(_native, "motion_lines")
    assert motion_fitter(None) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_tree_groups_finish_on_different_levels_and_keep_the_last_partial_group(dtype):
    from ra3d import _native

    # Each tree exits on the first feature at or below zero. A row can
    # reach a leaf at any of the first 31 levels, including the last lane.
    depth = 31
    codes = np.zeros((2, 64), dtype=np.int32)
    cuts = np.zeros((2, 64), dtype=np.float64)
    values = np.zeros_like(cuts)
    for j in range(depth):
        left, right = j + 32, j + 1
        codes[:, j] = left | (right << 6) | (j << 12)
        codes[j % 2, j] |= 1 << 19
    leaves = np.arange(depth, 64)
    codes[:, leaves] = leaves | (leaves << 6)
    values[:, leaves] = leaves * np.array([[0.125], [-0.0625]])
    levels = np.full(2, depth, dtype=np.int32)
    rng = np.random.default_rng(2007)
    matrix = rng.choice([np.nan, -1, 0, 1], size=(depth, 559)).astype(dtype)
    matrix[0, :16] = 0
    matrix[:, [31, 263, -1]] = 1
    matrix[:, 48] = np.nan
    expected = np.full(matrix.shape[1], 0.75)
    for tree in range(2):
        left = (matrix <= 0) | (np.isnan(matrix) & (np.arange(depth)[:, None] % 2 == tree))
        row = np.where(left.any(axis=0), left.argmax(axis=0) + 32, depth)
        expected += values[tree, row]
    for first, last in [(0, 0), (0, 16), (1, 16), (16, 32), (7, 264), (8, 559), (0, 559)]:
        data = _native.score(matrix, codes, cuts, values, levels, 0.75, first, last)
        np.testing.assert_array_equal(np.frombuffer(data, dtype=np.float64), expected[first:last])
