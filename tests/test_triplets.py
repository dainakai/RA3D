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
from ra3d.triplets import LAGS, TRIPLET_IDS, triplet_features

PLANES = DepthCalibration(74_900, 74_900)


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


def make_project(folder):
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
        mapping = write_table(
            pd.DataFrame(columns=["frame", "observed_track_id", "source_particle_id"]),
            folder / f"map-{s}.parquet",
        )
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
