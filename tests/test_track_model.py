"""The trajectory-only route must never require a hologram, crop or full model at inference."""

import json

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import load, save
import skops.io as sio
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ra3d.cli import main
from ra3d.config import STAGE1_FEATURES, STATIC_FEATURES, Units, paper_recipe
from ra3d.features import generate_candidates, static_features
from ra3d.extended_motion import extended_event_features
from ra3d.io import sha256, write_json
from ra3d.rerank import event_features
from ra3d.track_model import (
    _SCHEMA,
    _EXTENDED_SCHEMA,
    _FAST_SCHEMA,
    _FAST_SCREEN,
    TrackDetector,
    load_track_model,
    predict_tracks,
    track_proposals,
)
from ra3d.trajectory_export import export_track_model


def paths():
    rows = []
    for tid, end in [(81, 20), (109, 41), (156, 36)]:
        for frame in range(end):
            rows.append((tid, frame, 400.0 + 0.4 * tid + frame, 510.0 + frame / 2, 28.0 + frame / 8, 3.0))
    return pd.DataFrame(rows, columns=["track_id", "frame", "x", "y", "z", "diameter_px"])


def classifier(features):
    x = pd.DataFrame(np.zeros((2, len(features))), columns=features)
    return HistGradientBoostingClassifier(max_iter=1).fit(x, [0, 1])


def fixture_model(tracks, directory, *, extended=False):
    directory.mkdir()
    x = pd.DataFrame(np.zeros((2, len(STATIC_FEATURES))), columns=STATIC_FEATURES)
    models = {
        "screen": classifier(STAGE1_FEATURES),
        "static": classifier(STATIC_FEATURES),
        "offsets": {
            name: HistGradientBoostingRegressor(max_iter=1).fit(x, [1, 1])
            for name in ["frame_delta", "x_delta", "y_delta", "z_delta"]
        },
    }
    params = paper_recipe()["source_policy"]
    wide = generate_candidates(tracks, Units())
    sr = static_features(wide, tracks, units=Units()).assign(static_score=0.5)
    p, _ = track_proposals(sr, models["offsets"], params, 12)
    assert not p.empty and (p.candidate_frame == p.candidate_frame_raw + 1).all()
    features = extended_event_features(p, tracks, tracks) if extended else event_features(p, tracks)
    model = models["ranker"] = classifier(features.columns)
    path = directory / "trajectory.skops"
    sio.dump(models, path)
    write_json(
        {
            "schema": _EXTENDED_SCHEMA if extended else _SCHEMA,
            "sklearn_version": sklearn.__version__,
            "sha256": sha256(path),
            "features": list(model.feature_names_in_),
            "policy": params,
            "outside_fraction": 0.4,
        },
        directory / "trajectory.json",
    )


def test_track_only_cli_has_raw_identity_dedicated_scores_and_no_images(tmp_path):
    tracks = paths()
    path = tmp_path / "sample.parquet"
    tracks.to_parquet(path)
    root = tmp_path / "weights"
    fixture_model(tracks, root)
    output = tmp_path / "run"
    argv = [
        "infer-tracks",
        "--tracks",
        str(path),
        "--candidate-tracks",
        str(path),
        "--model",
        str(root),
        "--output",
        str(output),
        "--scene-id",
        "12",
        "--pixel-pitch-um",
        "9",
        "--cpu-threads",
        "1",
    ]
    assert main(argv) == 0
    result = pd.read_parquet(output / "predictions.parquet")
    assert result.candidate_id.is_unique and result.candidate_id.str.startswith("12:").all()
    assert result.method.eq("trajectory").all()
    assert result.image_enriched.eq(0).all()
    assert result.review_rank.tolist() == list(range(1, len(result) + 1))
    assert "proposal_score" in result and "paper_score" not in result
    record = json.loads((output / "run.json").read_text())
    assert record["units"]["pixel_pitch_um"] == 9 and record["rows"] == len(result)
    assert record["candidate_track_source"] == "separate_input"
    assert sorted(p.name for p in output.iterdir()) == [
        "predictions.csv",
        "predictions.parquet",
        "run.json",
        "tracks.parquet",
    ]
    compact = tmp_path / "compact"
    assert main([str(compact) if arg == str(output) else arg for arg in argv] + ["--compact"]) == 0
    assert sorted(p.name for p in compact.iterdir()) == ["predictions.parquet", "run.json"]
    pd.testing.assert_frame_equal(result, pd.read_parquet(compact / "predictions.parquet"), check_exact=True)
    assert main(argv) == 2
    with (root / "trajectory.skops").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_track_model(root)


def test_single_trajectory_has_no_proposals():
    table = paths().query("track_id==81")
    predictions, audit = predict_tracks(table, table, {}, {})
    assert predictions.empty and {"score", "candidate_id", "review_rank"} <= set(predictions)
    assert audit == {"wide": 0, "static": 0, "events": 0}


@pytest.mark.parametrize("extended", [False, True])
def test_exported_trajectory_model_preserves_predictions_and_identity(tmp_path, extended):
    tracks = paths()
    fit, numeric = tmp_path / "fitted", tmp_path / "numeric"
    fixture_model(tracks, fit, extended=extended)
    assert main(["export-track-model", "--model", str(fit), "--output", str(numeric)]) == 0
    assert {f.name for f in numeric.iterdir()} == {"trajectory.json", "deployment.json", "trees.safetensors"}
    assert (fit / "trajectory.json").read_bytes() == (numeric / "trajectory.json").read_bytes()
    source = tmp_path / "source.parquet"
    tracks.to_parquet(source, index=False)
    for directory in (fit, numeric):
        output = tmp_path / (directory.name + "-predictions")
        args = [
            "infer-tracks",
            "--model",
            str(directory),
            "--tracks",
            str(source),
            "--candidate-tracks",
            str(source),
            "--cpu-threads",
            "1",
            "--output",
            str(output),
        ]
        assert main(args) == 0
        audit = json.loads((output / "run.json").read_text())
        assert audit["model_sha256"] == sha256(fit / "trajectory.json")
        if directory == fit:
            assert "deployment" not in audit
        else:
            assert audit["deployment"]["weights_sha256"] == sha256(numeric / "trees.safetensors")
            assert audit["deployment"]["format"] == "ra3d.trajectory-trees.v1"
        assert audit["rows"] > 0
    for name in ("predictions.csv", "predictions.parquet"):
        assert (tmp_path / "fitted-predictions" / name).read_bytes() == (output / name).read_bytes()
    detector = TrackDetector(numeric)
    single = tracks.iloc[:1]
    empty, _ = detector.predict(single, candidate_tracks=single, cpu_threads=1)
    assert empty.empty


def test_trajectory_export_checks_files_stages_and_splits(tmp_path):
    fit, numeric = tmp_path / "fitted", tmp_path / "numeric"
    fixture_model(paths(), fit)
    export_track_model(fit, numeric)
    with pytest.raises(FileExistsError, match="empty"):
        export_track_model(fit, numeric)
    with pytest.raises(ValueError, match="original fitted"):
        export_track_model(numeric, tmp_path / "again")
    (numeric / "trajectory.skops").touch()
    with pytest.raises(ValueError, match="separate"):
        TrackDetector(numeric)
    (numeric / "trajectory.skops").unlink()
    weights, manifest = numeric / "trees.safetensors", numeric / "deployment.json"
    meta = json.loads(manifest.read_text())
    original = weights.read_bytes()
    weights.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="checksum"):
        TrackDetector(numeric)
    for failure, message in [
        ("missing", "dimensions"),
        ("shape", "dimensions"),
        ("extra", "Unexpected"),
        ("split", "split"),
        ("type", "tensor"),
        ("truncated", "payload"),
    ]:
        parts = load(original)
        if failure == "missing":
            del parts["offsets.x_delta.feature"]
        elif failure == "shape":
            parts["ranker.feature"] = np.zeros((1, 66), dtype=np.int16)
        elif failure == "extra":
            parts["alien"] = np.array([1])
        elif failure == "split":
            parts["static.feature"] = parts["static.feature"].copy()
            parts["static.feature"][0, 0] = len(STATIC_FEATURES)
        elif failure == "type":
            parts["screen.baseline"] = np.zeros(1, dtype=np.float32)
        weights.write_bytes(b"bad" if failure == "truncated" else save(parts))
        write_json({**meta, "weights_sha256": sha256(weights)}, manifest)
        with pytest.raises(ValueError, match=message):
            TrackDetector(numeric)
    weights.write_bytes(original)
    write_json({**meta, "format": "ra3d.triplet-trees.v1"}, manifest)
    with pytest.raises(ValueError, match="checksum"):
        TrackDetector(numeric)


def check_export_predictions(model, destination, tracks, projection=None):
    export_track_model(model, destination)
    original, exported = TrackDetector(model), TrackDetector(destination)
    options = dict(candidate_tracks=tracks, cpu_threads=1, projection=projection)
    expected, report = original.predict(tracks, **options)
    actual, copied = exported.predict(tracks, **options)
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    assert report["audit"] == copied["audit"] and report["model_sha256"] == copied["model_sha256"]


def test_prepare_trajectory_project_excludes_validation_and_refuses_fold_leak(tmp_path):
    from ra3d.workflow import prepare_training, load_prepared
    from ra3d.track_model import train_track_model

    tracks = paths()
    tracks.to_parquet(tmp_path / "tracks.parquet")
    raw = generate_candidates(tracks, Units())
    # One known event and multiple nearby alternatives suffice to exercise the data split.
    row = raw.iloc[0]
    pd.DataFrame(
        [
            dict(
                collision_event_id=1,
                frame=int(row.candidate_frame),
                x_um=row.x_um,
                y_um=row.y_um,
                z_um=row.z_um,
                parent1_id=1,
                parent2_id=2,
                child_id=3,
            )
        ]
    ).to_csv(tmp_path / "truth.csv", index=False)
    (tmp_path / "identity.csv").write_text("frame,observed_track_id,source_particle_id\n")
    scenes = [
        dict(
            id=s,
            split="train" if s < 4 else "validation",
            exhaustive_truth=True,
            tracks="tracks.parquet" if s < 4 else "absent.parquet",
            candidate_tracks="tracks.parquet" if s < 4 else "absent-raw.parquet",
            truth="truth.csv",
            mapping="identity.csv",
        )
        for s in range(1, 5)
    ]
    project = tmp_path / "project.yaml"
    write_json({"schema_version": 1, "scenes": scenes}, project)
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="acquisition or a precomputed image bank"):
        prepare_training(project, output)
    audit = prepare_training(project, output, trajectory_only=True, cpu_threads=1, parameters={"max_iter": 1})
    assert audit["validation_scenes"] == [4] and not (output / "validation").exists()
    for seed, record in audit["scenes"].items():
        for key in ["stage1_training_scenes", "static_training_scenes"]:
            assert set(record[key]) == {1, 2, 3} - {seed}
        assert record["units"] == vars(Units())
        assert record["separate_candidate_tracks"]
        pd.testing.assert_frame_equal(
            pd.read_parquet(output / f"train/scene{seed}/candidate_tracks.parquet"), tracks
        )
        assert not (output / f"train/scene{seed}/full.parquet").exists()
    with pytest.raises(ValueError, match="train-track-model"):
        load_prepared(output)
    weights = tmp_path / "quick-model"
    assert (
        main(
            [
                "train-track-model",
                "--prepared",
                str(output),
                "--output",
                str(weights),
                "--fast-screen",
                "--extended-motion",
                "--cpu-threads",
                "1",
            ]
        )
        == 0
    )
    _, cfg = load_track_model(weights)
    assert cfg["schema"] == _FAST_SCHEMA and cfg["fast_screen"] == _FAST_SCREEN and cfg["extended_motion"]
    check_export_predictions(weights, tmp_path / "numeric-v3", tracks)
    assert set(cfg["candidate_counts"]) == {"1", "2", "3"}
    assert all(0 < v["static"] < v["shortlist"] for v in cfg["candidate_counts"].values())
    from ra3d.track_model import _REFINED_SCHEMA, infer_tracks

    refined = tmp_path / "refined"
    assert (
        main(
            [
                "train-track-model",
                "--prepared",
                str(output),
                "--output",
                str(refined),
                "--fast-screen",
                "--refine-events",
                "--cpu-threads",
                "1",
            ]
        )
        == 0
    )
    model, recipe = load_track_model(refined)
    check_export_predictions(refined, tmp_path / "numeric-v4", tracks)
    assert recipe["schema"] == _REFINED_SCHEMA and len(recipe["features"]) == 300
    assert len(model["refinement"]) == 4
    single = tracks[tracks.track_id.eq(81)]
    empty, counts = predict_tracks(single, single, model, recipe)
    assert empty.empty and "candidate_frame_before_refinement" in empty and counts["shortlist"] == 0
    source = tmp_path / "tracks.parquet"
    infer_tracks(source, refined, tmp_path / "updated", candidate_tracks=source, cpu_threads=1)
    updated = pd.read_parquet(tmp_path / "updated" / "predictions.parquet")
    assert {"candidate_frame_raw", "candidate_frame_before_refinement", "candidate_frame"} <= set(updated)
    assert len(updated) > 0 and updated.candidate_id.is_unique
    with pytest.raises(ValueError, match="candidate-tracks"):
        infer_tracks(source, refined, tmp_path / "missing", cpu_threads=1)
    contextual = tmp_path / "context"
    assert (
        main(
            [
                "train-track-model",
                "--prepared",
                str(output),
                "--output",
                str(contextual),
                "--event-context",
                "--fast-screen",
                "--cpu-threads",
                "1",
                "--validate",
            ]
        )
        == 0
    )
    full, meta = load_track_model(contextual)
    check_export_predictions(contextual, tmp_path / "numeric-v5", tracks)
    assert meta["schema"] == "ra3d.trajectory.v5" and len(meta["features"]) == 361
    assert meta["features"][:300] == recipe["features"]
    assert all(m.n_features_in_ == 300 for m in full["refinement"].values())
    assert full["ranker"].n_features_in_ == 361
    more, _ = predict_tracks(tracks, tracks, full, meta)
    keys = ["candidate_frame", "x_um", "y_um", "z_um", "proposal_score"]
    pd.testing.assert_frame_equal(
        updated.set_index("candidate_id")[keys].sort_index(),
        more.set_index("candidate_id")[keys].sort_index(),
        check_exact=True,
    )
    timed = tmp_path / "timed"
    assert (
        main(
            [
                "train-track-model",
                "--prepared",
                str(output),
                "--output",
                str(timed),
                "--contact-timing",
                "--fast-screen",
                "--cpu-threads",
                "1",
                "--validate",
            ]
        )
        == 0
    )
    from ra3d.contact_timing import TIMING_FEATURES

    latest, timing = load_track_model(timed)
    assert timing["schema"] == "ra3d.trajectory.v6" and timing["features"] == meta["features"]
    for regressor in latest["refinement"].values():
        assert regressor.feature_names_in_.tolist() == recipe["features"] + TIMING_FEATURES
    revised, _ = predict_tracks(tracks, tracks, latest, timing)
    before = [f"{k}_before_refinement" for k in keys[:-1]] + ["proposal_score"]
    pd.testing.assert_frame_equal(
        more.set_index("candidate_id")[before].sort_index(),
        revised.set_index("candidate_id")[before].sort_index(),
        check_exact=True,
    )
    from ra3d.event_projection import EventProjection

    projection = EventProjection(74900, 74900, True)
    check_export_predictions(timed, tmp_path / "numeric-v6", tracks, projection)
    check_reference_predictions(tmp_path, output, timed, tracks)
    one_pass, prediction_audit = predict_tracks(tracks, tracks, latest, timing, projection=projection)
    assert "stable_depth_features" not in prediction_audit
    standalone = projection.from_tracks(revised, tracks, Units())
    pd.testing.assert_frame_equal(one_pass[standalone.columns], standalone, check_exact=True)
    stable, prediction_audit = predict_tracks(
        tracks, tracks, latest, timing, projection=projection, stable_depth_features=True
    )
    assert "base_survivor_delta_v_z" in prediction_audit["stable_depth_features"]["zeroed"]
    assert set(stable.candidate_id) == set(one_pass.candidate_id)
    empty, prediction_audit = predict_tracks(
        single, single, latest, timing, projection=projection, stable_depth_features=True
    )
    assert prediction_audit["stable_depth_features"]["zeroed"] == {}
    assert empty.empty and "projected_z" in empty
    with pytest.raises(ValueError, match="v6 trajectory"):
        predict_tracks(single, single, {}, {"schema": _SCHEMA}, stable_depth_features=True)
    with pytest.raises(ValueError, match="coordinate refinement"):
        predict_tracks(single, single, {}, {"schema": _SCHEMA}, projection=projection)
    metadata = timed / "trajectory.json"
    timing["contact_timing"]["half_width"] = 6
    write_json(timing, metadata)
    with pytest.raises(ValueError, match="contact timing"):
        load_track_model(timed)
    timing.pop("contact_timing")
    timing["schema"] = meta["schema"]
    write_json(timing, metadata)
    with pytest.raises(ValueError, match="feature order"):
        load_track_model(timed)
    meta["event_context"]["neighborhoods"]["near"][1] = 1
    write_json(meta, contextual / "trajectory.json")
    with pytest.raises(ValueError, match="event context"):
        load_track_model(contextual)
    shorter = tmp_path / "shorter"
    weights = tmp_path / "shorter-model"
    from ra3d.config import SHORT_HGB_PARAMS

    with pytest.raises(ValueError, match="trajectory-only"):
        prepare_training(project, shorter, fewer_trees=True)
    assert (
        main(
            [
                "prepare-training",
                "--project",
                str(project),
                "--output",
                str(shorter),
                "--trajectory-only",
                "--fewer-trees",
                "--cpu-threads",
                "1",
            ]
        )
        == 0
    )
    recipe_file = shorter / "prepared.json"
    prepared_meta = json.loads(recipe_file.read_text())
    assert prepared_meta["screening_parameters"] == SHORT_HGB_PARAMS
    assert not (shorter / "validation").exists()
    train_track_model(shorter, weights, prepared=True, fast_screen=True, cpu_threads=1)
    deployed, manifest = load_track_model(weights)
    check_export_predictions(weights, tmp_path / "numeric-short", tracks)
    assert manifest["screening_parameters"] == SHORT_HGB_PARAMS
    for key in ("screen", "static"):
        assert deployed[key].max_iter == 128 and deployed[key].learning_rate == 0.1
    prepared_meta["screening_parameters"]["learning_rate"] = 0.9
    write_json(prepared_meta, recipe_file)
    with pytest.raises(ValueError, match="screening parameters"):
        train_track_model(shorter, tmp_path / "invalid", prepared=True)
    manifest["screening_parameters"]["max_iter"] = 350
    write_json(manifest, weights / "trajectory.json")
    with pytest.raises(ValueError, match="screening parameters"):
        load_track_model(weights)
    audit["scenes"][2]["separate_candidate_tracks"] = False
    write_json(audit, output / "prepared.json")
    with pytest.raises(ValueError, match="candidate_tracks for scene 2"):
        train_track_model(output, tmp_path / "missing-raw", prepared=True, extended_motion=True)
    audit["scenes"][2]["separate_candidate_tracks"] = True
    audit["scenes"][2]["static_training_scenes"] = [1, 2, 3]
    write_json(audit, output / "prepared.json")
    with pytest.raises(ValueError, match="out-of-fold"):
        train_track_model(output, tmp_path / "bad-model", prepared=True)


def check_reference_predictions(tmp_path, prepared, model, tracks):
    from ra3d.track_model import fast_screen_mask, infer_tracks

    reference = tmp_path / "training-ranks"
    build = [
        "build-rank-reference",
        "--model",
        str(model),
        "--prepared",
        str(prepared),
        "--output",
        str(reference),
    ]
    assert main(build) == 0
    assert main(build) == 2
    detector = TrackDetector(tmp_path / "numeric-v6", rank_reference=reference)
    rows = []
    for scene in [1, 2, 3]:
        table = pd.read_parquet(prepared / f"train/scene{scene}/static_scored.parquet")
        rows.extend(table.loc[fast_screen_mask(table), "static_score"])
    np.testing.assert_array_equal(detector.rank_reference.scores, sorted(rows))
    assert not detector.rank_reference.scores.flags.writeable
    actual, report = detector.predict(tracks, candidate_tracks=tracks)
    audit = report["audit"]["rank_reference"]
    assert audit["model_sha256"] == sha256(model / "trajectory.json")
    assert set(audit["rows_by_scene"]) == {"1", "2", "3"}
    baseline, plain = TrackDetector(model).predict(tracks, candidate_tracks=tracks)
    assert "rank_reference" not in plain["audit"]
    assert sorted(baseline.candidate_id) == sorted(actual.candidate_id)
    expected = detector.rank_reference.percentile(actual.base_score)
    np.testing.assert_array_equal(actual["_policy_score"], expected)
    assert np.any(actual["_policy_score"].to_numpy() != baseline["_policy_score"].to_numpy())
    review = tmp_path / "reference-run"
    path = str(tmp_path / "tracks.parquet")
    assert (
        main(
            [
                "infer-tracks",
                "--tracks",
                path,
                "--candidate-tracks",
                path,
                "--model",
                str(model),
                "--rank-reference",
                str(reference),
                "--output",
                str(review),
                "--compact",
            ]
        )
        == 0
    )
    pd.testing.assert_frame_equal(actual, pd.read_parquet(review / "predictions.parquet"), check_exact=True)
    assert json.loads((review / "run.json").read_text())["audit"]["rank_reference"] == audit
    audit["rows_by_scene"].clear()
    single = tracks[tracks.track_id == 81]
    empty, record = detector.predict(single, candidate_tracks=single)
    assert empty.empty and len(record["audit"]["rank_reference"]["rows_by_scene"]) == 3
    with pytest.raises(ValueError, match="reusable"):
        infer_tracks(tracks, detector, tmp_path / "duplicate", rank_reference=reference)
    with pytest.raises(ValueError, match="mismatch"):
        TrackDetector(tmp_path / "numeric-v3", rank_reference=reference)


def test_extended_track_cli_selects_recipe_from_manifest_and_requires_raw_tracks(tmp_path, capsys):
    table = paths()
    weights = tmp_path / "weights"
    fixture_model(table, weights, extended=True)
    source = tmp_path / "smooth.parquet"
    raw = tmp_path / "raw.parquet"
    table.to_parquet(source)
    table.assign(z=table.z + 0.25).to_parquet(raw)
    output = tmp_path / "output"
    args = [
        "infer-tracks",
        "--model",
        str(weights),
        "--tracks",
        str(source),
        "--output",
        str(output),
        "--cpu-threads",
        "1",
    ]
    assert main(args) == 2
    assert "--candidate-tracks" in capsys.readouterr().err
    assert not output.exists()
    assert main(args + ["--candidate-tracks", str(raw)]) == 0
    record = json.loads((output / "run.json").read_text())
    assert record["model_schema"] == _EXTENDED_SCHEMA
    assert record["candidate_tracks_sha256"] == sha256(raw)
    assert record["predictions_sha256"] == sha256(output / "predictions.parquet")
    assert record["rows"] > 0
    assert pd.read_parquet(output / "predictions.parquet").score.between(0, 1).all()


@pytest.mark.parametrize("extended", [False, True])
def test_screen_metadata_controls_inference_and_input_requirements(tmp_path, extended):
    from ra3d.track_model import infer_tracks

    table = paths()
    root = tmp_path / "model"
    fixture_model(table, root, extended=extended)
    source = tmp_path / "tracks.parquet"
    table.to_parquet(source)
    manifest = root / "trajectory.json"
    meta = json.loads(manifest.read_text())
    meta.update(schema=_FAST_SCHEMA, extended_motion=extended, fast_screen=dict(_FAST_SCREEN))
    write_json(meta, manifest)
    if extended:
        with pytest.raises(ValueError, match="candidate-tracks"):
            infer_tracks(source, root, tmp_path / "no-raw", cpu_threads=1)
    log = infer_tracks(
        source, root, tmp_path / "complete", candidate_tracks=source if extended else None, cpu_threads=1
    )
    assert 0 < log["audit"]["static"] < log["audit"]["shortlist"] <= log["audit"]["wide"]
    assert log["audit"]["policy"]["input_candidates"] == log["audit"]["static"]
    assert log["rows"] > 0
    meta["extended_motion"] = not extended
    write_json(meta, manifest)
    with pytest.raises(ValueError, match="motion recipe"):
        load_track_model(root)
    meta["fast_screen"]["window_frames"] += 1
    write_json(meta, manifest)
    with pytest.raises(ValueError, match="screening recipe"):
        load_track_model(root)


def test_benchmark_alternates_loaded_models_and_cleans_only_scratch_directories(tmp_path):
    from pathlib import Path
    import runpy

    benchmark = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "benchmark_tracks.py"))[
        "benchmark"
    ]
    inputs = tmp_path / "tracks.parquet"
    table = paths()
    table.to_parquet(inputs)
    reference, alternative = tmp_path / "standard", tmp_path / "extended"
    fixture_model(table, reference)
    fixture_model(table, alternative, extended=True)
    output = tmp_path / "reports" / "timing.json"
    kwargs = dict(
        tracks=inputs,
        candidate_tracks=inputs,
        reference=reference,
        alternative=alternative,
        output=output,
        scene_id=88,
        units=Units(),
        cpu_threads=1,
        repeats=2,
    )
    with pytest.raises(ValueError, match="requires --triplets"):
        benchmark(blend_velocity=True, **kwargs)
    result = benchmark(**kwargs)
    assert sorted(output.parent.iterdir()) == [output]
    assert json.loads(output.read_text()) == result
    assert [p["first"] for p in result["reference"]["passes"]] == [True, False]
    assert [p["first"] for p in result["alternative"]["passes"]] == [False, True]
    assert result["alternative"]["schema"] == _EXTENDED_SCHEMA
    assert result["reference_over_alternative"]["wall_seconds"] > 0
    assert result["input_tracks_sha256"] == sha256(inputs)
    with pytest.raises(FileExistsError):
        benchmark(**kwargs)


def test_cpu_thread_budget_reaches_static_and_motion_windows(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from ra3d import track_model

    tracks = paths()
    fixture_model(tracks, tmp_path / "model", extended=True)
    detector = TrackDetector(tmp_path / "model")
    static = Mock(wraps=static_features)
    motion = Mock(wraps=extended_event_features)
    monkeypatch.setattr(track_model, "static_features", static)
    monkeypatch.setattr(track_model, "extended_event_features", motion)
    serial, _ = detector.predict(tracks, candidate_tracks=tracks, cpu_threads=1)
    parallel, _ = detector.predict(tracks, candidate_tracks=tracks, cpu_threads=3)
    pd.testing.assert_frame_equal(parallel, serial, check_exact=True)
    for stage in (static, motion):
        assert [call.kwargs["workers"] for call in stage.call_args_list] == [1, 3]
    assert not motion.call_args.kwargs["native_motion"]


def test_reused_detector_isolates_scenes_preserves_inputs_and_compact_files(tmp_path, monkeypatch):
    import ra3d.track_model as tm

    tracks = paths()
    root = tmp_path / "weights"
    fixture_model(tracks, root, extended=True)
    source = tmp_path / "tracks.parquet"
    tracks.to_parquet(source, index=False)
    full = tmp_path / "full"
    original = tm.infer_tracks(source, root, full, candidate_tracks=source, scene_id=77, cpu_threads=1)
    detector = tm.TrackDetector(root)

    def no_reload(*args, **kwargs):
        raise AssertionError("A second call must reuse the loaded models")

    monkeypatch.setattr(tm, "_load_track_model", no_reload)
    shuffled = tracks.sample(frac=1, random_state=231)
    snapshot = shuffled.copy(deep=True)
    p, info = detector.predict(shuffled, candidate_tracks=tracks, scene_id=77, cpu_threads=1)
    pd.testing.assert_frame_equal(shuffled, snapshot)
    assert info["input_tracks_sha256"] is None and info["output_mode"] == "memory"
    assert info["preloaded_model"] and not original["preloaded_model"]
    assert original["audit"] == info["audit"] and original["model_sha256"] == info["model_sha256"]
    pd.testing.assert_frame_equal(pd.read_parquet(full / "predictions.parquet"), p, check_exact=True)
    compact = tmp_path / "compact"
    minimal = tm.infer_tracks(
        source, detector, compact, compact=True, candidate_tracks=source, scene_id=78, cpu_threads=1
    )
    q = pd.read_parquet(compact / "predictions.parquet")
    assert (
        minimal["output_mode"] == "compact"
        and minimal["input_tracks_sha256"] == original["input_tracks_sha256"]
    )
    assert sorted(a.name for a in compact.iterdir()) == ["predictions.parquet", "run.json"]
    assert q.candidate_id.str.startswith("78:").all() and p.candidate_id.str.startswith("77:").all()
    pd.testing.assert_frame_equal(
        p.drop(columns=["candidate_id", "synth_seed"]),
        q.drop(columns=["candidate_id", "synth_seed"]),
        check_exact=True,
    )
    with pytest.raises(ValueError, match="frame keys"):
        detector.predict(tracks, candidate_tracks=tracks.iloc[1:])
    with pytest.raises(ValueError, match="CPU thread"):
        detector.predict(tracks, cpu_threads=0)
