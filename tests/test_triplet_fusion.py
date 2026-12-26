"""Check calibration, one-to-one support, provenance and three-role review."""

from __future__ import annotations

from io import StringIO
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import sha256, write_json, write_table
from ra3d.review import create_app, render_event_movie
from ra3d.triplet_fusion import combine_triplets, read_base_run

CAL = DepthCalibration(74900, 74900)
KW = dict(scene_id=42, calibration=CAL, units=Units())


def sample():
    positions = dict(
        y_um=100.0,
        z_um=800.0,
        measurement_first_plane_um=74900.0,
        event_origin_um=74900.0,
        projection_spacing_um=100.0,
    )
    base = pd.DataFrame(
        dict(
            candidate_id=["weaker", "best", "original", "weak-support"],
            vanished_track_id=[1, 1, 10, 1],
            survivor_track_id=[7, 5, 50, 5],
            candidate_frame_raw=[19, 19, 29, 39],
            candidate_frame=[20, 20, 30, 40],
            x_um=[990.0, 985.0, 1.0, 1000.0],
            score=[0.5, 0.9, 0.75, 0.8],
            synth_seed=42,
            method="trajectory",
            **positions,
        )
    )
    children = pd.DataFrame(
        dict(
            candidate_id=["child1", "child2", "child3", "child4", "child5"],
            small_parent_track_id=[1, 1, 1, 1, 1],
            large_parent_track_id=[5, 5, 5, 5, 5],
            child_track_id=[9, 8, 7, 9, 9],
            parent_frame=[18, 18, 40, 59, 79],
            candidate_frame_raw=[21, 21, 41, 60, 80],
            candidate_frame=[21, 21, 41, 60, 80],
            x_um=[1000.0, 992.0, 1001.0, 1500.0, 1000.0],
            score=[0.8, 0.7, 0.12, 0.2, 0.19],
            scene_id=42,
            method="triplets",
            **positions,
        )
    )
    return base, children


def test_select_highest_match_only_and_keep_both_sources():
    base, trips = sample()
    result, audit = combine_triplets(base, trips, **KW)
    assert audit["supported"] == 2 and audit["localized"] == 1 and audit["added"] == 1
    assert len(result) == 5 and result.score.is_monotonic_decreasing
    p = result.set_index("candidate_id")
    assert p.loc["best", "score"] == pytest.approx(0.98)
    assert p.loc["best", "triplet_action"] == "localized"
    assert p.loc["best", "candidate_frame"] == 21
    assert p.loc["best", "candidate_frame_raw"] == 19
    assert p.loc["best", "candidate_frame_before_triplets"] == 20
    assert p.loc["best", "x_um"] == 1000.0 and p.loc["best", "x_um_before_triplets"] == 985.0
    assert p.loc["best", "child_track_id"] == 9 and p.loc["best", "survivor_track_id"] == 5
    assert p.loc["weaker", "score"] == 0.5 and p.loc["weaker", "triplet_action"] == "original"
    assert p.loc["weak-support", "triplet_action"] == "supported"
    assert p.loc["weak-support", "candidate_frame"] == 40 and p.loc["weak-support", "triplet_frame"] == 41
    assert p.loc["weak-support", "score"] > 0.8
    assert p.loc["child4", "triplet_action"] == "added" and pd.isna(p.loc["child4", "survivor_track_id"])
    assert p.loc["child4", "score"] == 0.2
    assert set(p.index) == set(base.candidate_id) | {"child4"}
    assert result.synth_seed.eq(42).all()
    assert "triplet_action" not in base and "triplet_action" not in trips
    with pytest.raises(ValueError, match="original predictions"):
        combine_triplets(result, trips, **KW)


def test_rank_alternatives_keeps_all_sources_and_penalizes_duplicates_once():
    base, trips = sample()
    trips = trips.assign(identity_score=np.linspace(0.1, 0.9, len(trips)))
    before = base.copy(), trips.copy()
    result, audit = combine_triplets(base, trips, base_weight=0.2, keep_alternatives=True, **KW)
    pd.testing.assert_frame_equal(base, before[0])
    pd.testing.assert_frame_equal(trips, before[1])
    assert audit["keep_alternatives"] and audit["base_weight"] == 0.2
    assert audit["added"] == 5 and audit["supported_children"] == 3 and audit["localized"] == 0
    assert result.score.is_monotonic_decreasing
    assert result.review_rank.tolist() == list(range(1, 10))
    rows = result.set_index("candidate_id")
    assert set(rows.index) == set(base.candidate_id) | set(trips.candidate_id)
    for table, key in [(base, "score_before_triplets"), (trips, "triplet_score")]:
        original = table.set_index("candidate_id")
        for col in ["candidate_frame", "candidate_frame_raw", "x_um", "y_um", "z_um"]:
            np.testing.assert_array_equal(rows.loc[original.index, col], original[col])
        np.testing.assert_array_equal(rows.loc[original.index, key], original.score)
    a = 1 - (1 - 0.9) ** 0.2
    winner = np.sqrt(0.8 * (0.8 + 0.2 * a))
    assert rows.loc["child1", "score"] == pytest.approx(winner)
    assert rows.loc["child1", "supporting_base_id"] == "best"
    assert rows.loc["child2", "supporting_base_id"] == "best"
    assert pd.isna(rows.loc["child1", "competing_candidate_id"])
    assert rows.loc["best", "competing_candidate_id"] == "child1"
    assert rows.loc["best", "score"] == pytest.approx(a * (1 - winner))
    assert rows.loc["child2", "competing_candidate_id"] == "child1"
    assert rows.loc["child2", "competing_score"] == pytest.approx(winner)
    assert rows.loc["child2", "score"] == pytest.approx(np.sqrt(0.7 * (0.7 + 0.3 * a)) * (1 - winner))
    assert rows.loc["child5", "score"] == 0.19
    assert rows.loc["child5", "identity_score"] == 0.9
    assert pd.isna(rows.loc["best", "identity_score"])
    assert rows.loc["best", "triplet_action"] == "original"
    assert rows.loc["child1", "triplet_action"] == "added"


def test_alternatives_include_boundaries_and_use_unmodified_priorities():
    base, trips = sample()
    a = base.iloc[[1]].copy()
    b = trips.iloc[[0]].assign(candidate_frame=25, parent_frame=24, x_um=1335.0, z_um=3300.0)
    for changes, expected in [
        ({}, 1),
        (dict(candidate_frame=26, parent_frame=25), 0),
        (dict(y_um=101.0), 0),
        (dict(z_um=3300.1), 0),
    ]:
        rows, audit = combine_triplets(a, b.assign(**changes), keep_alternatives=True, **KW)
        assert audit["supported_children"] == audit["downranked"] == expected
        assert rows.competing_candidate_id.notna().sum() == expected
    # A beats B and B beats C. A lies outside C's neighbourhood.
    three = base.iloc[:3].assign(x_um=[10, 310, 610], candidate_frame=20, score=[0.9, 0.8, 0.7])
    result, _ = combine_triplets(three, trips.iloc[:0], keep_alternatives=True, **KW)
    by_id = result.set_index("candidate_id")
    assert by_id.loc["best", "score"] == pytest.approx(0.08)
    assert by_id.loc["original", "score"] == pytest.approx(0.14)
    assert by_id.loc["original", "competing_candidate_id"] == "best"


def test_repeat_contacts_use_final_coordinates_preserve_alternatives_and_restore_ties(monkeypatch):
    from ra3d import triplet_fusion as fusion

    # A and B lie exactly on all three boundaries. A wins the tie.
    # C can see B but not A. D is beyond the time limit, E beyond depth, F beyond XY.
    original = pd.DataFrame(
        dict(
            candidate_id=list("abcdef"),
            score=[0.84, 0.84, 0.81, 0.73, 0.72, 0.64],
            review_rank=range(1, 7),
            candidate_frame=[10, 17, 24, 2, 10, 10],
            x_um=[0, 210, 420, 0, -100, -210],
            y_um=[0, 280, 560, 0, 0, -281],
            z_um=[0, 2000, 4000, 0, -2001, 0],
            child_frame=[10, 24, 31, 2, 17, 17],
        )
    )
    ranked, audit = fusion._downrank_duplicates(original)
    assert audit == dict(
        downranked=2, frame_tolerance=7, xy_tolerance_um=350.0, z_tolerance_um=2000.0, exponent=0.5
    )
    assert ranked.candidate_id.tolist() == list("adefbc")
    assert ranked.review_rank.tolist() == list(range(1, 7))
    assert ranked.competing_candidate_id.dropna().tolist() == ["a", "b"]
    np.testing.assert_allclose(ranked.score, [0.84, 0.73, 0.72, 0.64, 0.84 * 0.4, 0.81 * 0.4])
    pd.testing.assert_frame_equal(fusion.restore_triplet_order(ranked), original, check_exact=True)
    with pytest.raises(ValueError, match="complete"):
        fusion.restore_triplet_order(ranked.iloc[1:])
    with pytest.raises(ValueError, match="duplicate downranking"):
        combine_triplets(sample()[0], ranked, **KW)
    monkeypatch.setattr(fusion, "_PAIR_LIMIT", 1)
    dense, info = fusion._downrank_duplicates(original)
    assert info == audit
    pd.testing.assert_frame_equal(dense, ranked, check_exact=True)


def test_pair_search_preserves_closed_cylinders_and_stable_ties():
    from ra3d.triplet_fusion import _nearby_pairs, _rivals

    rng = np.random.default_rng(42)
    points = rng.integers(-3, 4, size=(260, 4)).astype(float) * [3, 210, 280, 1250]
    points[:4] = [[0, 0, 0, 0], [5, 210, 280, 2500], [5, 210, 281, 2500], [0, 0, 0, 0]]
    scores = rng.choice([0.0, 0.1, 0.5, 1.0], len(points))
    dt, dx, dy, dz = (points[:, None, :] - points[None, :, :]).transpose(2, 0, 1)
    near = (abs(dt) <= 5) & (np.hypot(dx, dy) <= 350) & (abs(dz) <= 2500)
    assert near[0, 1] and not near[0, 2]
    i, j = _nearby_pairs(points)
    assert set(zip(i, j, strict=True)) == set(zip(*np.where(np.triu(near, 1)), strict=True))
    expected = np.where(near, scores, -1).argmax(axis=1)
    np.testing.assert_array_equal(_rivals((i[::-1], j[::-1]), scores), expected)


def test_dense_and_sparse_searches_give_identical_support_and_competition(monkeypatch):
    from ra3d import triplet_fusion as fusion

    base, trips = sample()
    base = base.assign(score=[0.4, 0.4, 0.0, 1.0])
    trips = trips.assign(score=[0.4, 0.4, 1.0, 0.0, 0.0])
    expected, counts = combine_triplets(base, trips, keep_alternatives=True, base_weight=0.2, **KW)
    monkeypatch.setattr(fusion, "_PAIR_LIMIT", 2)
    # Bound can be loose on a table that is dense in time and depth only.
    far = np.zeros((20, 4))
    far[:, 1] = np.arange(20) * 1000
    i, j = fusion._nearby_pairs(far)
    assert not len(i) and not len(j)
    assert fusion._nearby_pairs(np.zeros((2000, 4))) is None
    assert fusion._nearby_pairs(np.full((3, 4), 1e200)) is None
    got, audit = combine_triplets(base, trips, keep_alternatives=True, base_weight=0.2, **KW)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    assert audit == counts
    assert got.set_index("candidate_id").loc["child1", "supporting_base_id"] == "weaker"


def test_alternatives_empty_endpoints_ties_and_invalid_inputs(tmp_path):
    from ra3d.triplet_model import infer_triplets

    base, trips = sample()
    for a, b in ((base, trips.iloc[:0]), (base.iloc[:0], trips), (base.iloc[:0], trips.iloc[:0])):
        out, _ = combine_triplets(a, b, keep_alternatives=True, **KW)
        assert len(out) == len(a) + len(b)
        assert out.score.between(0, 1).all()
    same = base.iloc[:2].assign(score=1.0)
    zero = trips.iloc[:1].assign(score=0.0)
    out, _ = combine_triplets(same, zero, keep_alternatives=True, base_weight=0.2, **KW)
    assert out.candidate_id.tolist() == ["weaker", "best", "child1"]
    assert out.score.tolist() == [1.0, 0.0, 0.0]
    assert out.competing_candidate_id.iloc[1:].eq("weaker").all()
    with pytest.raises(ValueError, match="duplicate"):
        combine_triplets(same, zero.assign(candidate_id="weaker"), keep_alternatives=True, **KW)
    with pytest.raises(ValueError, match="requires --base-run"):
        infer_triplets("missing", "missing", tmp_path / "out", keep_alternatives=True, **KW)


def test_review_alternatives_keeps_track_ids_and_child_roles(tmp_path):
    base, trips = sample()
    big = 2**53 + 3
    base.loc[0, "vanished_track_id"] = big
    trips.loc[0, "child_track_id"] = big
    combined, _ = combine_triplets(base, trips.assign(identity_score=0.7), keep_alternatives=True, **KW)
    records = combined.set_index("candidate_id")
    assert int(records.loc["weaker", "vanished_track_id"]) == big
    assert int(records.loc["child1", "child_track_id"]) == big
    app = create_app(
        write_table(combined, tmp_path / "p.parquet"),
        write_table(observations(), tmp_path / "t.parquet"),
        tmp_path / "review",
    )
    client = app.test_client()
    assert client.get("/api/events/child2").json["event"]["review_triplet"]
    pair = client.get("/api/events/best").json
    assert not pair["event"]["review_triplet"]
    assert [x["role"] for x in pair["tracks"]] == ["vanished", "survivor"]
    queue = client.get("/api/events").json["events"]
    assert len(queue) == 9
    other = client.get("/api/events/child2").json["event"]
    assert queue[other["competing_rank"] - 1]["candidate_id"] == other["competing_candidate_id"]
    assert "competing_candidate_id" in client.get("/export.csv").text


def test_proximity_is_cylindrical_and_includes_boundaries():
    p, t = sample()
    a = p.iloc[[1]].copy()
    b = t.iloc[[0]].assign(candidate_frame=25, parent_frame=24, x_um=1335.0, z_um=3300.0)
    assert combine_triplets(a, b, **KW)[1]["localized"] == 1
    for changes in [dict(candidate_frame=26, parent_frame=25), dict(y_um=101.0), dict(z_um=3300.1)]:
        assert combine_triplets(a, b.assign(**changes), **KW)[1]["added"] == 1


def test_missing_or_incompatible_metadata_and_empty_results(tmp_path):
    p, t = sample()
    for name, value in [
        ("measurement_first_plane_um", 64900),
        ("event_origin_um", 74000),
        ("projection_spacing_um", 10),
        ("synth_seed", 43),
        ("score", 1.1),
    ]:
        with pytest.raises(ValueError):
            combine_triplets(p.assign(**{name: value}), t, **KW)
    with pytest.raises(ValueError, match="calibrated run"):
        combine_triplets(p.drop(columns="event_origin_um"), t, **KW)
    with pytest.raises(ValueError, match="frame lag"):
        combine_triplets(p, t.assign(parent_frame=100), **KW)
    with pytest.raises(ValueError, match="different parent"):
        combine_triplets(p, t.assign(large_parent_track_id=t.small_parent_track_id), **KW)
    for a, b, n in [
        (p, t.iloc[:0], 4),
        (p.iloc[:0].drop(columns="synth_seed"), t, 3),
        (p.iloc[:0], t.iloc[:0], 0),
    ]:
        out, _ = combine_triplets(a, b, **KW)
        assert len(out) == n
    write_table(p, tmp_path / "predictions.parquet")
    write_json(
        dict(scene_id=42, units=vars(Units()), candidate_tracks_sha256="source", rows=len(p)),
        tmp_path / "run.json",
    )
    assert read_base_run(tmp_path, 42, Units(), "source")[1]["predictions_sha256"] == sha256(
        tmp_path / "predictions.parquet"
    )
    with pytest.raises(ValueError, match="same raw"):
        read_base_run(tmp_path, 42, Units(), "different")
    with pytest.raises(ValueError, match="scene ID"):
        read_base_run(tmp_path, 43, Units(), "source")
    write_json(
        dict(
            scene_id=42,
            units=vars(Units()),
            candidate_tracks_sha256="source",
            rows=len(p),
            predictions_sha256="different",
        ),
        tmp_path / "run.json",
    )
    with pytest.raises(ValueError, match="checksum"):
        read_base_run(tmp_path, 42, Units(), "source")


def observations():
    return pd.DataFrame(
        [
            dict(track_id=i, frame=f, x=80.0 + i, y=80.0, z=5.0, diameter_px=9.0)
            for f in range(10, 85)
            for i in (1, 5, 7, 8, 9, 10, 50)
        ]
    )


@pytest.mark.parametrize("combined", [True, False])
def test_review_and_export_split_the_child_from_both_parents(tmp_path, combined):
    p, t = sample()
    # The large parent's trajectory continues under the child's ID.
    t.loc[0, "child_track_id"] = 5
    events = combine_triplets(p, t, **KW)[0] if combined else t
    app = create_app(
        write_table(events, tmp_path / "events.parquet"),
        write_table(observations(), tmp_path / "tracks.parquet"),
        tmp_path / "review",
    )
    client = app.test_client()
    token = re.search(r'name="csrf-token" content="([^"]+)"', client.get("/").text).group(1)
    queue = client.get("/api/events").json["events"]
    assert len(queue) == len(events)
    event = "best" if combined else "child1"
    url = f"/api/events/{event}"
    data = client.get(url).json
    assert data["event"]["review_triplet"] and data["event"]["review_frame"] == 21
    assert [t["role"] for t in data["tracks"]] == ["small_parent", "large_parent", "child"]
    assert [t["track_id"] for t in data["tracks"]] == [1, 5, 5]
    assert max(p["frame"] for p in data["tracks"][1]["points"]) == 20
    assert min(p["frame"] for p in data["tracks"][2]["points"]) == 21
    if combined:
        pair = client.get("/api/events/weak-support").json
        assert not pair["event"]["review_triplet"] and pair["event"]["review_frame"] == 39
        assert [x["role"] for x in pair["tracks"]] == ["vanished", "survivor"]
    resp = client.post(url + "/review", json=dict(label="collision"), headers={"X-CSRF-Token": token})
    assert resp.status_code == 200
    row = pd.read_csv(StringIO(client.get("/export.csv").text)).iloc[0]
    assert row.child_track_id == 5 and row.small_parent_track_id == 1 and row.parent_frame == 18
    assert row.candidate_id == event and row.candidate_frame == 21


def test_movie_includes_both_endpoints_across_a_broken_track(tmp_path):
    _, t = sample()
    event = t.iloc[0].to_dict()
    event["parent_frame"] = 10
    frames = []

    def intensity(frame, z):
        frames.append(frame)
        return np.tile(np.linspace(0.0, 1.0, 180), (180, 1))

    reconstructor = SimpleNamespace(
        acquisition=SimpleNamespace(frames=pd.DataFrame(index=range(10, 23))), intensity=intensity
    )
    measured = observations().query("(frame==10 and track_id in [1,5]) or (frame>=21 and track_id==9)")
    path = tmp_path / "movie.gif"
    result = render_event_movie(event, measured, reconstructor, path, after=1)
    assert frames == list(range(10, 23)) and result["frames"] == 13
    with Image.open(path) as movie:
        assert movie.n_frames == 13


def test_combining_refined_triplets_retains_measured_child_and_missing_support():
    base, observations = sample()
    children = observations.assign(
        child_x_um=observations.x_um + 5,
        child_y_um=observations.y_um,
        child_z_um=observations.z_um - 10,
        triplet_refined_xy=True,
        triplet_refined_z=False,
    )
    combined, _ = combine_triplets(base, children, **KW)
    by_id = combined.set_index("candidate_id")
    assert by_id.loc["best", "child_x_um"] == 1005.0
    assert by_id.loc["best", "triplet_x_um"] == by_id.loc["best", "x_um"] == 1000.0
    assert by_id.loc["child4", "child_x_um"] == 1505.0
    assert by_id.loc["weak-support", "child_x_um"] == 1006.0
    assert by_id.loc["weak-support", "x_um"] == 1000.0
    assert by_id.loc["best", "triplet_refined_xy"] and not by_id.loc["best", "triplet_refined_z"]
    assert pd.isna(by_id.loc["original", "triplet_refined_xy"])
    assert pd.isna(by_id.loc["original", "child_x_um"])


def test_corrected_child_association_and_review_use_different_frames(tmp_path):
    base, trips = sample()
    corrected = trips.assign(
        child_frame=trips.candidate_frame,
        child_x_um=trips.x_um,
        child_y_um=trips.y_um,
        child_z_um=trips.z_um,
        exact_frame_score=0.15,
        offset_xy_weight=0.8,
    )
    corrected.loc[0, "candidate_frame"] = 20
    combined, _ = combine_triplets(base, corrected, **KW)
    row = combined.set_index("candidate_id").loc["best"]
    assert row.candidate_frame == row.triplet_frame == 20
    assert row.child_frame == 21 and row.parent_frame == 18 and row.candidate_frame_raw == 19
    assert row.exact_frame_score == 0.15 and row.offset_xy_weight == 0.8
    assert pd.isna(combined.set_index("candidate_id").loc["original", "child_frame"])
    app = create_app(
        write_table(combined, tmp_path / "p.parquet"),
        write_table(observations(), tmp_path / "t.parquet"),
        tmp_path / "review",
    )
    client = app.test_client()
    record = client.get("/api/events/best").json
    assert record["event"]["review_frame"] == 21 and record["event"]["candidate_frame"] == 20
    assert min(point["frame"] for point in record["tracks"][2]["points"]) == 21
    assert "child_frame" in client.get("/export.csv").text
    with pytest.raises(ValueError, match="observed child"):
        combine_triplets(base, corrected.assign(child_frame=18), **KW)


def test_base_weight_changes_only_scores_and_review_order():
    base, trips = sample()
    # A 0.30 unsupported proposal drops behind a standalone child scored at 0.20.
    base.loc[base.candidate_id.eq("weaker"), "score"] = 0.30
    classic, audit = combine_triplets(base, trips, **KW)
    result, weighted = combine_triplets(base, trips, base_weight=0.5, **KW)
    assert weighted.pop("base_weight") == 0.5 and weighted == audit
    assert result.score.is_monotonic_decreasing
    assert result.review_rank.tolist() == list(range(1, len(result) + 1))
    assert result.candidate_id.tolist() != classic.candidate_id.tolist()
    p = result.set_index("candidate_id")
    for name, row in p.iterrows():
        b = 0 if name == "child4" else row.score_before_triplets
        q = 0 if pd.isna(row.triplet_score) else row.triplet_score
        assert row.score == pytest.approx(1 - np.sqrt(1 - b) * (1 - q))
    assert p.loc["child4", "score"] == 0.2
    assert p.loc["original", "score"] == 0.5

    def stable(frame):
        return frame.set_index("candidate_id").sort_index().drop(columns=["score", "review_rank"])

    pd.testing.assert_frame_equal(stable(result), stable(classic), check_exact=True)
    pd.testing.assert_frame_equal(
        combine_triplets(base, trips, base_weight=1.0, **KW)[0], classic, check_exact=True
    )


def test_base_weight_endpoints_tiny_scores_and_invalid_settings(tmp_path):
    from ra3d.triplet_model import infer_triplets

    base, trips = sample()
    tiny = 1e-22
    endpoint = base.assign(score=[0, 1, tiny, 0.7])
    with np.errstate(all="raise"):
        result, _ = combine_triplets(endpoint, trips.iloc[:0], base_weight=0.5, **KW)
    scores = result.set_index("candidate_id").score
    assert scores["weaker"] == 0.0 and scores["best"] == 1.0
    assert scores["original"] == pytest.approx(0.5 * tiny, abs=1e-35)
    for bad in [True, False, 0, -2, None, "1", np.nan, np.inf]:
        with pytest.raises(ValueError, match="positive finite"):
            combine_triplets(base, trips, base_weight=bad, **KW)
    with pytest.raises(ValueError, match="requires --base-run"):
        infer_triplets(tmp_path / "tracks", tmp_path / "model", tmp_path / "output", base_weight=0.5, **KW)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("combined", [True, False])
def test_identity_queue_preserves_collision_ranks_status_and_export(tmp_path, combined):
    base, trips = sample()
    trips["identity_score"] = [0.15, 0.3, 0.35, 0.97, 0.93]
    events = combine_triplets(base, trips, **KW)[0] if combined else trips
    app = create_app(
        write_table(events, tmp_path / "events.parquet"),
        write_table(observations(), tmp_path / "tracks.parquet"),
        tmp_path / "review",
    )
    client = app.test_client()
    html = client.get("/").text
    assert 'id="order"' in html and 'id="min-score"' in html
    token = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)
    original = client.get("/api/events").json["events"]
    assert len(original) == 5
    ids = [r["candidate_id"] for r in original]
    expected = [r for r in original if r["identity_score"] is not None]
    ordered = client.get("/api/events?order=identity").json
    assert ordered["filtered"] == len(expected) == (3 if combined else 5)
    assert ordered["events"] == sorted(expected, key=lambda row: -row["identity_score"])
    first = ordered["events"][0]
    assert first["candidate_id"] == "child4" and first["review_rank"] == ids.index("child4") + 1
    assert first["score"] == 0.2 and first["identity_score"] == 0.97
    small = client.get("/api/events?order=identity&min_score=0.2&limit=1").json
    assert small["events"] == [first]
    remain = client.get("/api/events?order=identity&min_score=0.201").json
    assert all(r["score"] >= 0.201 for r in remain["events"])
    assert remain["filtered"] == 2
    assert client.get("/api/events?order=identity&min_score=1").json["events"] == []
    assert client.get("/api/events?order=identity&offset=1&limit=1").json["events"] == ordered["events"][1:2]
    response = client.post(
        "/api/events/child4/review", json={"label": "ambiguous"}, headers={"X-CSRF-Token": token}
    )
    assert response.status_code == 200
    assert client.get("/api/events?order=identity&label=unreviewed").json["filtered"] == len(expected) - 1
    labeled = client.get("/api/events?label=ambiguous").json["events"][0]
    assert labeled["candidate_id"] == "child4" and labeled["review_rank"] == first["review_rank"]
    row = pd.read_csv(StringIO(client.get("/export.csv").text)).iloc[0]
    assert row.identity_score == 0.97 and row.score == 0.2
    for bad in ("min_score=-1", "min_score=1.2", "min_score=nan", "min_score=xx", "order=unknown"):
        assert client.get("/api/events?" + bad).status_code == 400


def test_old_review_queues_do_not_offer_missing_identity_scores(tmp_path):
    base, trips = sample()
    trackfile = write_table(observations(), tmp_path / "tracks.parquet")
    old = create_app(write_table(trips, tmp_path / "v1.parquet"), trackfile, tmp_path / "v1")
    client = old.test_client()
    assert 'id="order"' not in client.get("/").text
    assert client.get("/api/events?order=identity").status_code == 400
    assert client.get("/api/events?order=score").status_code == 200
    for bad in (np.nan, -0.5, 2.0):
        invalid = trips.assign(identity_score=bad)
        with pytest.raises(ValueError):
            combine_triplets(base, invalid, **KW)
        with pytest.raises(ValueError, match="identity score"):
            create_app(write_table(invalid, tmp_path / "bad.parquet"), trackfile, tmp_path / "bad")


def later_candidates():
    from ra3d.triplet_support import SUGGESTED

    base, trips = sample()
    trips = trips.assign(
        child_frame=trips.candidate_frame,
        child_x_um=trips.x_um,
        child_y_um=trips.y_um,
        child_z_um=trips.z_um,
        offset_xy_weight=0.5,
        exact_frame_score=0.7,
        identity_score=0.3,
    )
    first = [8, 5, 2**53 + 1, 19, 22, 0.81]
    other = [5, 1, 8, 40, 43, 0.73]
    for key, v, w in zip(SUGGESTED, first, other, strict=True):
        dtype = "float64" if key == "suggested_identity_score" else "Int64"
        trips[key] = pd.array([v, None, w, None, None], dtype=dtype)
    obs = observations()
    child = obs[obs.track_id == 8].assign(track_id=2**53 + 1)
    return base, trips, pd.concat([obs, child], ignore_index=True)


@pytest.mark.parametrize("mode", ["single", "fused", "separate"])
def test_later_child_review_shares_one_label_and_keeps_collision_order(tmp_path, mode):
    base, trips, tracks = later_candidates()
    events = (
        trips
        if mode == "single"
        else combine_triplets(base, trips, keep_alternatives=mode == "separate", **KW)[0]
    )
    client = create_app(
        write_table(events, tmp_path / "p.parquet"),
        write_table(tracks, tmp_path / "t.parquet"),
        tmp_path / "review",
    ).test_client()
    html = client.get("/").text
    assert 'id="observation"' in html and 'id="later-only"' in html
    token = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)
    headers = {"X-CSRF-Token": token}
    original = client.get("/api/events").json["events"]
    subset = client.get("/api/events?later_only=1").json["events"]
    assert len(subset) == 2
    assert subset == [row for row in original if row["suggested_identity_score"] is not None]
    assert client.get("/api/events?later_only=1&min_score=1").json["filtered"] == 0
    assert client.get("/api/events?later_only=2").status_code == 400
    event_id = "best" if mode == "fused" else "child1"
    url = "/api/events/" + event_id
    data = client.get(url).json
    alt = data["later"]
    assert data["event"]["review_frame"] == 21 and alt["event"]["review_frame"] == 22
    assert data["event"]["candidate_frame"] == alt["event"]["candidate_frame"] == 21
    assert data["event"]["identity_score"] == 0.3 and alt["event"]["identity_score"] == 0.81
    assert data["event"]["score"] == alt["event"]["score"]
    assert alt["event"]["child_track_id"] == str(2**53 + 1)
    assert alt["movie_url"] != data["movie_url"]
    assert [r["track_id"] for r in alt["tracks"]] == [8, 5, 2**53 + 1]
    assert max(p["frame"] for p in alt["tracks"][0]["points"]) == 21
    assert min(p["frame"] for p in alt["tracks"][2]["points"]) == 22
    if mode == "fused":
        weak = client.get("/api/events/weak-support").json
        assert weak["event"]["candidate_frame"] == 40 and not weak["event"]["review_triplet"]
        assert weak["later"]["event"]["candidate_frame"] == 40
        assert weak["later"]["event"]["review_triplet"]
        assert weak["later"]["event"]["review_frame"] == 43
    assert (
        client.post(
            url + "/review", json={"label": "collision", "note": "later"}, headers=headers
        ).status_code
        == 200
    )
    assert client.get("/api/events?later_only=1&label=unreviewed").json["filtered"] == 1
    exported = pd.read_csv(StringIO(client.get("/export.csv").text), dtype=str)
    assert len(exported) == 1 and exported.candidate_id.iloc[0] == event_id
    assert exported.child_track_id.iloc[0] == "9"
    assert exported.suggested_child_track_id.iloc[0] == str(2**53 + 1)
    assert exported.note.iloc[0] == "later"


def test_later_child_movie_has_its_own_cache_and_requires_valid_measurements(tmp_path, monkeypatch):
    from ra3d import review

    _, rows, tracks = later_candidates()
    trackfile = write_table(tracks, tmp_path / "tracks.parquet")
    bad = rows.copy()
    bad.loc[0, "suggested_child_frame"] = None
    with pytest.raises(ValueError, match="suggested triplet"):
        create_app(write_table(bad, tmp_path / "bad.parquet"), trackfile, tmp_path / "invalid")
    client = create_app(
        write_table(rows, tmp_path / "pred.parquet"), trackfile, tmp_path / "review", acquisition="test"
    ).test_client()
    token = re.search(r'name="csrf-token" content="([^"]+)"', client.get("/").text).group(1)
    calls = []

    def render(event, table, engine, path):
        calls.append(event["review_frame"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GIF89a")

    monkeypatch.setattr(review, "Acquisition", SimpleNamespace(load=lambda path: None))
    monkeypatch.setattr(review, "Reconstructor", lambda *a: None)
    monkeypatch.setattr(review, "render_event_movie", render)

    def movie(query="", candidate="child1"):
        url = f"/api/events/{candidate}/render{query}"
        return client.post(url, headers={"X-CSRF-Token": token}, json={})

    info = client.get("/api/events/child1").json
    assert not info["has_movie"] and not info["later"]["has_movie"]
    assert movie().json["url"] == info["movie_url"]
    partial = client.get("/api/events/child1").json
    assert partial["has_movie"] and not partial["later"]["has_movie"]
    for _ in range(2):
        assert movie("?observation=later").json["url"] == info["later"]["movie_url"]
    assert calls == [21, 22]
    assert client.get("/api/events/child1").json["later"]["has_movie"]
    reopened = create_app(tmp_path / "pred.parquet", trackfile, tmp_path / "review").test_client()
    assert reopened.get("/api/events/child1").json["later"]["has_movie"]
    assert movie("?observation=later", "child2").status_code == 400
    assert movie("?observation=other").status_code == 400
