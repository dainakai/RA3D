"""Motion, provenance and supervision invariants for an observation-level triplet detector."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ra3d.cli import main
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, write_json, write_table
from ra3d.triplet_model import TripletDetector, _suppress, train_triplets, triplet_targets
from ra3d.triplets import LAGS, TRIPLET_IDS, _ordered_rows, triplet_features

PLANES = DepthCalibration(74_900, 74_900)


@pytest.mark.parametrize("observations", [1 << 21, (1 << 21) + 1])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_triplet_order_matches_three_key_sort_across_index_limit(observations, dtype):
    high = observations - 1
    rows = np.array(
        [(high, high, high), (3, 5, 8), (3, 4, high), (3, 5, 1), (0, 0, 0), (0, high, 0), (3, 5, 8)],
        dtype=dtype,
    )
    expected = rows[np.lexsort(rows.T[::-1])]
    result = np.column_stack(_ordered_rows(*rows.T, observations))
    np.testing.assert_array_equal(result, expected, strict=True)
    empty = np.column_stack(_ordered_rows(*rows[:0].T, observations))
    np.testing.assert_array_equal(empty, rows[:0], strict=True)


def observations(frame=18, lag=1, child=90):
    d = np.cbrt(10.0**3 + 14.0**3)
    return pd.DataFrame(
        [
            (50, frame - lag, 80.0, 84.0, 5.0, 10.0),
            (70, frame - lag, 92.0, 84.0, 5.0, 14.0),
            (child, frame, 89.0, 84.0, 5.0, d),
        ],
        columns=["track_id", "frame", "x", "y", "z", "diameter_px"],
    )


@pytest.mark.parametrize("lag", LAGS)
@pytest.mark.parametrize("child", [90, 50, 70])
def test_three_observations_no_continuity_required(lag, child):
    tracks = observations(lag=lag, child=child)
    events, x = triplet_features(tracks, DepthCalibration(75_000, 74_900))
    assert len(events) == 1 and x.shape == (1, 115)
    row = events.iloc[0]
    assert list(row[TRIPLET_IDS]) == [50, 70, child]
    assert row.parent_frame == 18 - lag and row.candidate_frame == 18
    assert list(row[["x_um", "y_um", "z_um"]]) == [890.0, 840.0, 500.0]
    assert x.lag[0] == lag
    assert all(col not in x for col in [*TRIPLET_IDS, "candidate_frame", "frame", "scene_id", "score"])
    assert x.new_child[0] == (child == 90)
    assert x.volume_abs[0] < 1e-9
    assert x.xy_gap[0] == 0.0
    assert np.isnan(x.a_velocity_x[0]) and np.isnan(x.c_velocity_z[0])
    events2, x2 = triplet_features(tracks.sample(frac=1, random_state=7), PLANES)
    assert events2.z_um[0] == 400.0
    pd.testing.assert_frame_equal(x, x2, check_exact=True)


def test_dense_neighborhood_is_not_truncated_to_eight():
    # All pairs are eligible, and each parent pair has ten possible child IDs.
    parents = pd.DataFrame(
        dict(track_id=np.arange(11), frame=100, x=50.0 + np.arange(11), y=70.0, z=3.0, diameter_px=12.0)
    )
    children = pd.DataFrame(
        dict(track_id=np.arange(100, 110), frame=101, x=55.0, y=70.0, z=3.0, diameter_px=np.cbrt(2) * 12.0)
    )
    table = pd.concat([parents, children], ignore_index=True)
    p, x = triplet_features(table, PLANES)
    expected = {(a, b, c) for a, b in combinations(parents.track_id, 2) for c in children.track_id}
    assert len(p) == len(expected) == 550
    assert set(p[TRIPLET_IDS].itertuples(index=False, name=None)) == expected
    q, y = triplet_features(table.sample(frac=1, random_state=19), PLANES)
    pd.testing.assert_frame_equal(p, q, check_exact=True)
    pd.testing.assert_frame_equal(x, y, check_exact=True)


def test_feature_blocks_preserve_float_bits_and_parent_order(monkeypatch):
    from ra3d import triplets

    # Each time window has different coordinates and child velocities. Some
    # lags cross a partial last block, others have no candidates at all.
    parts = []
    for i in range(13):
        group = observations(frame=100 * i + 15, lag=7 if i % 3 else 1)
        last = group.iloc[[-1]]
        if i % 2:
            group = pd.concat([group, last.assign(frame=last.frame + 1, x=last.x + 0.125 * i)])
        parts.append(group.assign(track_id=group.track_id + 300 * i, z=group.z + i * 0.17))
    tracks = pd.concat(parts, ignore_index=True)
    events, features = triplet_features(tracks, PLANES)
    assert len(events) == 13 and set(features.lag) == {1, 7}
    assert features.c_velocity_x.isna().sum() == 7
    monkeypatch.setattr(triplets, "_FEATURE_BLOCK", 3)
    split, packed = triplet_features(tracks, PLANES)
    pd.testing.assert_frame_equal(split, events, check_exact=True)
    pd.testing.assert_frame_equal(packed, features, check_exact=True)
    data = packed.to_numpy()
    assert data.dtype == np.float32 and data.T.flags.c_contiguous
    np.testing.assert_array_equal(data.view("u4"), features.to_numpy().view("u4"))


def test_empty_features_retain_the_classifier_schema():
    tracks = observations()
    events, features = triplet_features(tracks, PLANES)
    empty, inputs = triplet_features(tracks.iloc[:1], PLANES)
    pd.testing.assert_frame_equal(empty, events.iloc[:0])
    pd.testing.assert_frame_equal(inputs, features.iloc[:0])


def test_gap_and_physical_guards():
    for tracks in [
        observations(lag=2),
        observations().assign(diameter_px=1.0),
        observations().iloc[:1],
        observations().assign(z=[1.0, 100.0, 1.0]),
        observations().assign(x=[20.0, 300.0, 21.0]),
    ]:
        events, x = triplet_features(tracks, PLANES)
        assert events.empty and x.shape == (0, 115)
    unbroken = observations().iloc[:2]
    sustained = pd.concat([unbroken, unbroken.assign(frame=18), observations().iloc[2:]])
    assert triplet_features(sustained, PLANES)[0].empty
    with pytest.raises(ValueError, match="one recording"):
        triplet_features(observations().assign(scene_id=[1, 1, 2]), PLANES)
    with pytest.raises(ValueError, match="duplicate"):
        triplet_features(pd.concat([observations()] * 2), PLANES)
    with pytest.raises(ValueError, match="finite"):
        triplet_features(observations(), DepthCalibration(np.inf, 0))
    with pytest.raises(ValueError, match="positive"):
        triplet_features(observations(), PLANES, Units(fps=0))


def test_matching_prefers_verified_identities_once_per_lag():
    truth = pd.DataFrame(
        [
            dict(
                collision_event_id=12,
                frame=18,
                x_um=890.0,
                y_um=840.0,
                z_um=400.0,
                parent1_id=2,
                parent2_id=1,
                child_id=3,
            )
        ]
    )
    a = observations()
    b = observations(lag=3).iloc[:2]
    table = pd.concat([a, b, a.iloc[:1].assign(track_id=80, x=79.0)], ignore_index=True)
    events, x = triplet_features(table, PLANES)
    mapping = table.loc[table.track_id.ne(80), ["frame", "track_id"]].rename(
        columns={"track_id": "observed_track_id"}
    )
    mapping["source_particle_id"] = mapping.observed_track_id.map({50: 1, 70: 2, 90: 3})
    # Deliberately give the wrong parent the better volume consistency.
    x["volume_abs"] = events.small_parent_track_id.ne(80).astype(float)
    y = triplet_targets(events, x, truth, mapping)
    assert y.sum() == 2
    assert set(events.loc[y.astype(bool), "parent_frame"]) == {15, 17}
    assert events.loc[y.astype(bool), "small_parent_track_id"].eq(50).all()
    blind = triplet_targets(events, x, truth, mapping.iloc[:0])
    assert events.loc[blind.astype(bool), "small_parent_track_id"].eq(80).sum() == 1
    assert triplet_targets(events, x, truth.assign(frame=19), mapping).sum() == 0
    with pytest.raises(ValueError, match="duplicate"):
        triplet_targets(events, x, truth, pd.concat([mapping, mapping]))


def test_suppression_keeps_distinct_contacts_and_does_not_chain():
    p = pd.DataFrame(
        dict(
            candidate_frame=[20, 25, 30, 20, 20],
            x_um=[0.0, 350.0, 700.0, 351.0, 0.0],
            y_um=0.0,
            z_um=[0.0, 2000.0, 0.0, 0.0, 2001.0],
            score=[0.95, 0.9, 0.85, 0.8, 0.7],
        )
    )
    assert _suppress(p).score.to_list() == [0.95, 0.85, 0.8, 0.7]


def make_project(folder, *, with_identities=False):
    scenes = []
    for s in range(3):
        samples = []
        targets = []
        for i in range(8):
            t = 50 * i + 30
            points = observations(frame=t).assign(scene_id=s)
            samples.append(points.assign(track_id=points.track_id + 100 * i))
            if i % 2 == 0:
                targets.append(
                    dict(
                        collision_event_id=i,
                        frame=t,
                        x_um=890.0,
                        y_um=840.0,
                        z_um=400.0,
                        parent1_id=4,
                        parent2_id=5,
                        child_id=8,
                    )
                )
        tracks = write_table(pd.concat(samples), folder / f"raw-{s}.parquet")
        labels = write_table(pd.DataFrame(targets), folder / f"truth-{s}.parquet")
        rows = pd.concat(samples)[["frame", "track_id"]].rename(columns={"track_id": "observed_track_id"})
        rows["source_particle_id"] = (rows.observed_track_id % 100).map({50: 4, 70: 5, 90: 8})
        mapping = write_table(rows if with_identities else rows.iloc[:0], folder / f"map-{s}.parquet")
        scenes.append(
            dict(
                id=s,
                split="train",
                exhaustive_truth=True,
                tracks="unused-smoothed.parquet",
                candidate_tracks=tracks.name,
                truth=labels.name,
                mapping=mapping.name,
            )
        )
    # These files must never be opened during training, even with --validate.
    scenes.append(
        dict(
            id=99,
            split="validation",
            exhaustive_truth=True,
            tracks="sealed-raw.parquet",
            truth="sealed-events.parquet",
            mapping="sealed-map.parquet",
        )
    )
    project = folder / "project.yaml"
    project.write_text(yaml.safe_dump(dict(schema_version=1, scenes=scenes)))
    return project


def test_training_and_cli_roundtrip(tmp_path: Path):
    project = make_project(tmp_path)
    model = tmp_path / "model"
    result = train_triplets(project, model, calibration=PLANES, validate=True, cpu_threads=1)
    assert result["training_scenes"] == [0, 1, 2] and result["development"]["truth_events"] == 12
    for scene, record in result["scenes"].items():
        assert scene not in record["fold"]["training_scenes"]
        assert record["positives"] == 4
    src = tmp_path / "raw-0.parquet"
    out = tmp_path / "detections"
    args = [
        "infer-triplets",
        "--model",
        str(model),
        "--tracks",
        str(src),
        "--cpu-threads",
        "1",
        "--measurement-first-plane-um",
        "74900",
        "--event-origin-um",
        "74900",
        "--output",
        str(out),
    ]
    assert main(args) == 0
    assert main(args) == 2
    detector = TripletDetector(model)
    pred, audit = detector.predict(read_table(src), scene_id=0, calibration=PLANES, cpu_threads=1)
    pd.testing.assert_frame_equal(read_table(out / "predictions.parquet"), pred, check_exact=True)
    assert len(pred) == audit["retained"] == 8
    assert pred.candidate_id.is_unique and pred.score.is_monotonic_decreasing
    with pytest.raises(ValueError, match="motion verifier"):
        detector.predict(read_table(src), scene_id=0, calibration=PLANES, refine_position=True)
    _, different = detector.predict(
        read_table(src), scene_id=0, calibration=PLANES, units=Units(fps=1000), cpu_threads=1
    )
    assert "Frame rate" in different["warning"] and "warning" not in audit
    with pytest.raises(ValueError, match="scene_id"):
        detector.predict(read_table(src), scene_id=1, calibration=PLANES)
    none, _ = detector.predict(observations().iloc[:1], scene_id=9, calibration=PLANES)
    assert none.empty and "score" in none
    path = model / "triplets.json"
    manifest = json.loads(path.read_text())
    write_json({**manifest, "features": manifest["features"][::-1]}, path)
    with pytest.raises(ValueError, match="feature order"):
        TripletDetector(model)
    write_json({**manifest, "weights_sha256": "mismatch"}, path)
    with pytest.raises(ValueError, match="checksum"):
        TripletDetector(model)


def test_triplet_benchmark_checks_repeated_predictions_and_raw_hash(tmp_path):
    import runpy

    from ra3d.io import sha256

    benchmark = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "benchmark_tracks.py"))[
        "benchmark"
    ]
    model = tmp_path / "model"
    train_triplets(make_project(tmp_path), model, calibration=PLANES, cpu_threads=1)
    tracks = tmp_path / "raw-0.parquet"
    kwargs = dict(
        tracks=tracks,
        reference=model,
        alternative=model,
        triplet_calibration=PLANES,
        output=tmp_path / "times.json",
        scene_id=0,
        units=Units(),
        cpu_threads=1,
        repeats=1,
    )
    with pytest.raises(ValueError, match="one raw track file"):
        benchmark(candidate_tracks=tracks, **kwargs)
    with pytest.raises(ValueError, match="projection is incompatible"):
        benchmark(projection=PLANES, **kwargs)
    with pytest.raises(ValueError, match="learned offsets"):
        benchmark(blend_velocity=True, **kwargs)
    report = benchmark(**kwargs)
    assert report["triplet_calibration"] == vars(PLANES)
    assert report["blend_velocity"] is False
    assert report["reference"]["predictions_csv_sha256"] == report["alternative"]["predictions_csv_sha256"]
    assert report["input_tracks_sha256"] == sha256(tracks)
    assert report["reference"]["median_compute_seconds"] > 0
    assert "tree_acceleration" not in report["reference"]["counts"]
    kwargs["output"] = tmp_path / "modes.json"
    paired = benchmark(alternative_compact=True, **kwargs)
    full, compact = paired["reference"], paired["alternative"]
    assert (full["output_mode"], compact["output_mode"]) == ("review", "compact")
    assert full["predictions_parquet_sha256"] == compact["predictions_parquet_sha256"]
    assert full["predictions_csv_sha256"] and compact["predictions_csv_sha256"] is None
    assert set(full["table_bytes"]) == {"tracks.parquet", "predictions.parquet", "predictions.csv"}
    assert compact["table_bytes"] == {"predictions.parquet": full["table_bytes"]["predictions.parquet"]}


def test_scene_reuse_and_partial_truth_are_rejected(tmp_path):
    project = make_project(tmp_path)
    content = yaml.safe_load(project.read_text())
    content["scenes"][0]["exhaustive_truth"] = False
    project.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="Complete event truth"):
        train_triplets(project, tmp_path / "bad", calibration=PLANES)
    content["scenes"][0]["exhaustive_truth"] = True
    content["scenes"][1]["candidate_tracks"] = content["scenes"][0]["candidate_tracks"]
    project.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="share observations"):
        train_triplets(project, tmp_path / "bad", calibration=PLANES)


def test_empty_truth_contributes_reviews_but_has_undefined_scene_ap():
    from ra3d.rerank import development_metrics, rerank

    p, _ = triplet_features(observations(), PLANES)
    p["score"] = 0.9
    truth = p.rename(columns={"candidate_frame": "frame"}).assign(collision_event_id=1)
    metrics = development_metrics({0: p, 1: p}, {0: truth, 1: truth.iloc[:0]}, strict=True)
    assert metrics["per_scene_ap"] == {0: 1.0, 1: None}
    assert metrics["event_ap"] == 0.5 and metrics["strict_3d"]["event_ap"] == 0.5
    with pytest.raises(ValueError, match="before combining triplets"):
        rerank(p, observations(), None)


def test_motion_features_use_competing_lags_and_physical_origin():
    from ra3d._core.windows import TrackIndex
    from ra3d.triplet_motion import verification_features

    # One sustained incoming pair and one outgoing child with a new ID.
    at = observations(frame=100)
    rows = [at.iloc[:2].assign(frame=t) for t in range(67, 100)]
    rows.extend(at.iloc[2:].assign(frame=t) for t in range(100, 135))
    data = pd.concat(rows, ignore_index=True)
    idx = TrackIndex(data)

    def motion(offset):
        calibration = DepthCalibration(74900, 74900 + offset)
        p, x = triplet_features(data, calibration)
        score = np.zeros(len(x))
        score[(p.candidate_frame == 100) & (x.lag == 1)] = 0.85
        score[(p.candidate_frame == 100) & (x.lag == 3)] = 0.002
        score[(p.candidate_frame == 100) & (x.lag == 7)] = 0.0009
        score[(p.candidate_frame == 101) & (x.lag == 3)] = 0.003
        return verification_features(p, x, score, idx, calibration, Units())

    p, x = motion(0.0)
    assert len(p) == 2 and x.shape == (2, 277)
    assert p.triplet_initial_score.tolist() == [0.85, 0.003]
    assert x.q_count.tolist() == [2, 1]
    assert x.q_q3[0] == pytest.approx(0.002)
    assert x.q_q7[0] == 0 and x.q_follow_score[0] == pytest.approx(0.003)
    assert x.q_precede_score[1] == pytest.approx(0.85)
    assert x.fit12_small_count[0] == 11 and x.fit26_child_count[0] == 22
    assert x.fit12_volume_abs[0] == pytest.approx(0, abs=1e-5)
    assert x.fit26_child_observation_z[0] == 0.0
    assert not set(x.columns).intersection([*TRIPLET_IDS, "scene_id", "candidate_frame", "parent_frame"])
    shifted, other = motion(10_000.0)
    assert shifted.z_um.eq(p.z_um - 10_000.0).all()
    pd.testing.assert_frame_equal(x, other, check_exact=True)


def test_motion_verification_nested_validation_and_persistence(tmp_path):
    project = make_project(tmp_path)
    model = tmp_path / "motion"
    args = [
        "train-triplets",
        "--project",
        str(project),
        "--validate",
        "--verify-motion",
        "--cpu-threads",
        "1",
        "--measurement-first-plane-um",
        "74900",
        "--event-origin-um",
        "74900",
        "--output",
        str(model),
    ]
    assert main(args) == 0
    path = model / "triplets.json"
    spec = json.loads(path.read_text())
    assert spec["schema"] == "ra3d.triplets.v2"
    assert len(spec["motion"]["features"]) == 277
    for scene in range(3):
        other = [s for s in range(3) if s != scene]
        row = spec["scenes"][str(scene)]
        assert row["motion"]["initial_training_scenes"] == other
        assert row["fold"]["training_scenes"] == other
        assert row["fold"]["inner_training_scenes"] == {str(s): [k for k in other if k != s] for s in other}
        assert row["motion"]["positives"] == 4
    detector = TripletDetector(model)
    out, audit = detector.predict(
        read_table(tmp_path / "raw-0.parquet"), scene_id=0, calibration=PLANES, cpu_threads=1
    )
    assert audit["retained"] == 8 and "triplet_initial_score" in out
    assert out.score.is_monotonic_decreasing
    empty, audit = detector.predict(observations().iloc[:1], scene_id=8, calibration=PLANES, cpu_threads=1)
    assert empty.empty and "triplet_initial_score" in empty
    assert audit["unique_children"] == 0
    empty, audit = detector.predict(
        observations().iloc[:1], scene_id=8, calibration=PLANES, cpu_threads=1, refine_position=True
    )
    assert empty.empty and "child_z_um" in empty
    assert audit["position_refinement"]["z_supported"] == 0
    replay = tmp_path / "refined"
    assert (
        main(
            [
                "infer-triplets",
                "--model",
                str(model),
                "--tracks",
                str(tmp_path / "raw-0.parquet"),
                "--measurement-first-plane-um",
                "74900",
                "--event-origin-um",
                "74900",
                "--cpu-threads",
                "1",
                "--refine-position",
                "--output",
                str(replay),
            ]
        )
        == 0
    )
    refined = read_table(replay / "predictions.parquet")
    assert refined.candidate_id.equals(out.candidate_id) and refined.score.equals(out.score)
    assert refined.child_z_um.equals(out.z_um)
    write_json({**spec, "motion": {**spec["motion"], "recipe": {}}}, path)
    with pytest.raises(ValueError, match="recipe"):
        TripletDetector(model)
    write_json({**spec, "motion": {**spec["motion"], "weights_sha256": "invalid"}}, path)
    with pytest.raises(ValueError, match="checksum"):
        TripletDetector(model)
    write_json({k: v for k, v in spec.items() if k != "motion"}, path)
    with pytest.raises(ValueError, match="recipe"):
        TripletDetector(model)


def test_parallel_search_keeps_dense_neighbors_and_exact_boundary():
    from scipy.spatial import cKDTree
    from ra3d.triplets import _neighbors

    # The last point lies on the search boundary. Both the fixed buffer
    # and the complete fallback must work on a multi-worker batch.
    tree = cKDTree(np.c_[np.arange(11) / 10, np.zeros((11, 3))])
    queries = np.zeros((8200, 4))
    queries[-2, 0] = 2.0
    queries[-1, 0] = 3.0
    one = _neighbors(tree, queries, 1.0, 1)
    many = _neighbors(tree, queries, 1.0, 4)
    for a, b in zip(one, many, strict=True):
        np.testing.assert_array_equal(a, b)
    left, columns = many
    assert (left == 0).sum() == 11
    assert (left == 8198).sum() == 1 and columns[left == 8198].item() == 10
    assert not (left == 8199).any()


@pytest.mark.parametrize("verify,augment", [(False, False), (True, False), (False, True)])
def test_saved_fold_replays_strictly_excluded_predictions(tmp_path, verify, augment):
    from ra3d.io import sha256

    project = make_project(tmp_path)
    root = tmp_path / "saved"
    result = train_triplets(
        project,
        root,
        calibration=PLANES,
        cpu_threads=1,
        verify_motion=verify,
        augment_measurements=augment,
        save_fold_models=True,
    )
    assert result["development"]["truth_events"] == 12
    for scene in range(3):
        folder = root / "folds" / f"scene{scene}"
        record = result["scenes"][scene]["fold"]
        assert sha256(folder / "triplets.json") == record["model_sha256"]
        detector = TripletDetector(folder)
        assert detector.config["training_scenes"] == [k for k in range(3) if k != scene]
        assert str(scene) not in detector.config["scenes"]
        assert detector.config["development"] is None
        for key, info in detector.config["scenes"].items():
            assert "fold" not in info
            if augment:
                assert detector.config["schema"] == "ra3d.triplets.v3"
                assert set(info["motion"]["augmented"]) == {"diameter", "all"}
                assert detector.verifier.max_iter == 220
            if verify or augment:
                assert info["motion"]["initial_training_scenes"] == [
                    k for k in range(3) if k not in (scene, int(key))
                ]
        raw = read_table(tmp_path / f"raw-{scene}.parquet")
        p, _ = detector.predict(raw, scene_id=scene, calibration=PLANES, cpu_threads=1)
        pd.testing.assert_frame_equal(p, read_table(folder.with_suffix(".parquet")), check_exact=True)

    if augment:
        recipe = result["motion"]["recipe"]
        write_json(
            {**result, "motion": {**result["motion"], "recipe": {**recipe, "augmentation": {}}}},
            root / "triplets.json",
        )
        with pytest.raises(ValueError, match="verifier recipe"):
            TripletDetector(root)


def test_noise_study_replays_clean_folds_and_rejects_changed_data(monkeypatch, tmp_path):
    import runpy

    from ra3d.measurement_noise import CASES, TRAIN_SEED

    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    stress = runpy.run_path(str(examples / "stress_triplets.py"))["stress"]
    project = make_project(tmp_path)
    model = tmp_path / "model"
    fitted = train_triplets(
        project, model, calibration=PLANES, cpu_threads=1, augment_measurements=True, save_fold_models=True
    )
    kwargs = dict(project=project, model=model, cpu_threads=1)
    output = tmp_path / "stress"
    with pytest.raises(ValueError, match="seed"):
        stress(**kwargs, output=output, seed=TRAIN_SEED)
    with pytest.raises(ValueError, match="budgets"):
        stress(**kwargs, output=output, review_budgets=[-1])
    with pytest.raises(ValueError, match="blend-velocity"):
        stress(**kwargs, output=output, blend_velocity=True)
    report = stress(**kwargs, output=output)
    assert set(report["summaries"]) == set(CASES)
    assert report["summaries"]["clean"]["metrics"] == fitted["development"]
    assert report["scenes"][0]["clean"]["observations"] == 24
    refined = stress(**kwargs, output=tmp_path / "refined-stress", refine_position=True)
    assert refined["refine_position"] and not report["refine_position"]
    assert (
        refined["summaries"]["clean"]["metrics"]["predicted_events"]
        == fitted["development"]["predicted_events"]
    )
    with pytest.raises(FileExistsError):
        stress(**kwargs, output=output)
    path = tmp_path / "raw-0.parquet"
    original = read_table(path)
    write_table(original.assign(x=original.x + 0.1), path)
    with pytest.raises(ValueError, match="Changed training data"):
        stress(**kwargs, output=tmp_path / "changed")


def test_raw_only_comparison_checks_project_content_units_and_source_files(monkeypatch, tmp_path):
    import runpy

    from ra3d.io import sha256
    from ra3d.triplet_model import _training_files

    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    check = runpy.run_path(str(examples / "compare_triplets.py"))["_check_triplet_project"]
    project = make_project(tmp_path)
    training = _training_files(project, PLANES)
    manifest = dict(
        project_sha256=sha256(project),
        training_scenes=list(training),
        scenes={
            str(key): dict(units=vars(units), sha256={k: sha256(v) for k, v in paths.items()})
            for key, (paths, units) in training.items()
        },
    )
    check(project, manifest, PLANES)
    with pytest.raises(ValueError, match="exact project"):
        check(project, {**manifest, "project_sha256": "wrong"}, PLANES)
    with pytest.raises(ValueError, match="Different training"):
        check(project, {**manifest, "training_scenes": [0, 1, 99]}, PLANES)
    first = manifest["scenes"]["0"]
    first["units"]["fps"] = 2.0
    with pytest.raises(ValueError, match="units"):
        check(project, manifest, PLANES)
    first["units"]["fps"] = Units().fps
    first["sha256"]["raw"] = "wrong"
    with pytest.raises(ValueError, match="observations"):
        check(project, manifest, PLANES)


def test_event_position_keeps_measured_child_and_requires_incoming_and_outgoing_support():
    from ra3d.triplet_position import refine_positions

    events = pd.DataFrame(
        dict(candidate_frame=[10, 10, 11, 20], child_track_id=[1, 2, 1, 9], x_um=50.0, y_um=20.0, z_um=900.0)
    )
    # The first child has four agreeing paths. The second has no incoming fit.
    # The third has agreeing Z but incompatible XY. The fourth has only XY support.
    lost = [np.nan] * 3
    incoming = np.array([[40, 20, 700], lost, [10, 20, 710], [40, 20, 50]])
    outgoing = np.array([[30, 20, 680], [25, 30, 700], [130, 20, 700], [35, 20, 3000]])
    fits = [(incoming, outgoing), (incoming.copy(), outgoing.copy())]
    selected = events.iloc[[3, 0, 1, 2]].reset_index(drop=True)
    actual, audit = refine_positions(selected, events, fits, DepthCalibration(75100, 74900), Units())
    assert audit["z_supported"] == audit["xy_blended"] == 2
    assert actual.triplet_refined_xy.tolist() == [True, True, False, False]
    assert actual.triplet_refined_z.tolist() == [False, True, False, True]
    assert actual.x_um.tolist() == [45.0, 45.0, 50.0, 50.0]
    assert actual.z_um.tolist() == [900.0, 800.0, 900.0, 810.0]
    assert actual.child_x_um.eq(50.0).all() and actual.child_z_um.eq(900.0).all()
    assert selected.z_um.eq(900.0).all() and "child_x_um" not in selected
    assert incoming[0, 2] == 700
    with pytest.raises(ValueError, match="Missing motion fits"):
        refine_positions(selected, events.iloc[1:], fits, PLANES, Units())


def test_position_refinement_uses_two_sided_fits_without_changing_verifier_inputs():
    from ra3d._core.windows import TrackIndex
    from ra3d.triplet_motion import verification_features
    from ra3d.triplet_position import refine_positions

    at = observations(frame=100)
    incoming = [at.iloc[:2].assign(frame=t) for t in range(67, 100)]
    outgoing = [at.iloc[2:].assign(frame=t) for t in range(101, 135)]
    # Make only the first post-contact measurement an axial outlier.
    table = pd.concat([*incoming, at.iloc[2:].assign(z=11.0), *outgoing], ignore_index=True)
    index = TrackIndex(table)
    p, x = triplet_features(table, PLANES)
    score = np.where((p.candidate_frame == 100) & (x.lag == 1), 0.5, 0.0)
    args = p, x, score, index, PLANES, Units()
    expected, first = verification_features(*args)
    paths = []
    children, second = verification_features(*args, position_fits=paths)
    pd.testing.assert_frame_equal(expected, children, check_exact=True)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    result, audit = refine_positions(children, children, paths, PLANES, Units())
    assert audit["z_supported"] == len(result) == 1
    assert result.child_z_um.iloc[0] == 1000.0
    assert result.z_um.iloc[0] == 400.0
    assert result.candidate_frame.iloc[0] == 100


def test_child_ellipsoid_keeps_the_boundary_and_applies_the_diameter_gate():
    # Two equal parents at 800 and 900 um. The one-frame radii are 750 and 1800 um.
    radius = 0.85 * 750
    depth = 0.85 * 1800
    d = np.cbrt(2 * 100.0**3)
    parent = observations().iloc[:2].assign(x=[80.0, 90.0], y=50.0, z=10.0, diameter_px=10.0)
    kids = pd.DataFrame(
        dict(
            track_id=np.arange(100, 107),
            frame=18,
            x=85.0 + np.array([radius, radius + 1e-7, 0, 0, radius, 0, 0]) / 10,
            y=50.0,
            z=10.0 + np.array([0, 0, depth, depth + 1e-7, depth, 0, 0]) / 100,
            diameter_px=d * np.array([1.0] * 5 + [1.15 - 1e-8, 1.15 + 1e-8]) / 10,
        )
    )
    events, _ = triplet_features(pd.concat([parent, kids], ignore_index=True), PLANES)
    assert events.child_track_id.tolist() == [100, 102, 105]
