"""Contact-time corrections must preserve selection, review keys and measured coordinates."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from ra3d.cli import main
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, write_json
from ra3d.triplet_model import TripletDetector
from ra3d.triplet_offsets import apply_offsets, fit_offsets, load_offsets, offset_targets, save_offsets

CALIBRATION = DepthCalibration(74900, 74900)


def test_nearest_offset_labels_use_a_cylinder_preserve_large_frame_ids_and_handle_no_truth():
    t = 2**55
    events = pd.DataFrame(
        dict(
            candidate_frame=[t, t - 1, t + 4, t + 5, t],
            x_um=[0.0, -350, 0.0, 0.0, 330.0],
            y_um=[0.0, 0.0, 0.0, 0.0, 130.0],
            z_um=[0.0, 0.0, -1500.0, 1501.0, 0.0],
        )
    )
    truth = pd.DataFrame(dict(frame=[t + 1], x_um=0.0, y_um=0.0, z_um=0.0))
    x = pd.DataFrame(dict(q_prior=[1.0, 0.25, 0.04, 0.01, 0.5]))
    sample = offset_targets(events, x, truth, 0.25)
    assert sample.rows.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(sample.delta, [[1, 0, 0, 0], [2, 350, 0, 0], [-3, 0, 0, 1500]])
    np.testing.assert_allclose(sample.weights, [0.3, 0.175, 0.1])
    for p, table in [(events.iloc[:0], truth), (events, truth.iloc[:0])]:
        result = offset_targets(p, x, table, 0.25)
        assert result.delta.shape == (0, 4) and not len(result.weights)
    with pytest.raises(ValueError, match="No child"):
        fit_offsets([SimpleNamespace(features=x, offsets=result)])


def test_protect_exact_child_clip_times_and_blend_small_shifts():
    frame = np.int64(2**55)
    events = pd.DataFrame(
        dict(
            candidate_id=list("abcd"),
            candidate_frame=frame,
            child_x_um=0.0,
            child_y_um=0.0,
            child_z_um=900.0,
            parent_frame=frame - np.array([1, 3, 7, 11]),
            score=[0.9, 0.8, 0.7, 0.6],
            x_um=10.0,
            y_um=0.0,
            z_um=200.0,
            triplet_refined_z=True,
            triplet_refined_xy=True,
        )
    )
    f = pd.DataFrame(dict(x=[1.0, 2.0, 3.0, 4.0]))

    def reg(values):
        return SimpleNamespace(predict=lambda x: np.array(values))

    models = dict(
        candidate_frame=reg([-5.0, -2.0, 1.0, 4.0]),
        x_um=reg([0.0, 25.0, 40.0, 300.0]),
        y_um=reg([0.0, 0.0, 0.0, 400.0]),
        z_um=reg([10.0, -10.0, 2000.0, -2000.0]),
        exact=SimpleNamespace(
            predict_proba=lambda x: np.array([[0.7, 0.3], [0.5, 0.5], [0.9, 0.1], [1.0, 0.0]])
        ),
    )
    p, audit = apply_offsets(events, f, models, frame + 2)
    assert audit == dict(frame_updates=2, clipped_frames=2, protected_frames=1, motion_xy_used=2)
    assert (p.candidate_frame - frame).tolist() == [0, 0, 1, 2]
    assert p.child_frame.eq(frame).all() and p.parent_frame.equals(events.parent_frame)
    assert p.candidate_id.equals(events.candidate_id) and p.score.equals(events.score)
    np.testing.assert_allclose(p.x_um, [10.0, 17.5, 40.0, 210.0])
    np.testing.assert_allclose(p.y_um, [0.0, 0.0, 0.0, 280.0])
    np.testing.assert_array_equal(p.z_um, [910.0, 890.0, 2400.0, -600.0])
    assert p.child_z_um.eq(900.0).all() and events.z_um.eq(200.0).all()
    with pytest.raises(ValueError, match="Invalid triplet offset"):
        apply_offsets(events, f, models | dict(z_um=reg([np.nan] * 4)), frame + 2)
    with pytest.raises(ValueError, match="Invalid observation interval"):
        apply_offsets(events, f, models, frame - 1)
    with pytest.raises(ValueError, match="one feature"):
        apply_offsets(events, f.iloc[:-1], models, frame + 2)
    empty, zero = apply_offsets(events.iloc[:0], f.iloc[:0], models, frame + 2)
    assert empty.empty and not any(zero.values())


def test_velocity_blend_uses_final_shift_and_reports_missing_motion_fallbacks():
    frame = np.int64(2**55)
    events = pd.DataFrame(
        dict(
            candidate_id=list("abcdef"),
            candidate_frame=frame,
            parent_frame=frame - np.array([1, 3, 7, 7, 3, 11]),
            child_x_um=1000.0,
            child_y_um=300.0,
            child_z_um=400.0,
            x_um=1001.0,
            y_um=299.0,
            z_um=390.0,
            triplet_refined_z=True,
            triplet_refined_xy=True,
            score=np.linspace(0.9, 0.3, 6),
        )
    )
    features = pd.DataFrame(
        dict(
            raw_a_velocity_x=[10, 10, 10, 10, np.nan, 10],
            raw_a_velocity_y=0.0,
            raw_b_velocity_x=100.0,
            raw_b_velocity_y=0.0,
            raw_c_velocity_x=[200, 200, 20, np.nan, np.nan, 500],
            raw_c_velocity_y=[0, 0, 40, np.nan, np.nan, 0],
            raw_lag=[1, 3, 7, 7, 3, 11],
            raw_small=100.0,
            raw_large=200.0,
            raw_step_x=120.0,
            raw_step_y=0.0,
        )
    )

    def reg(values):
        return SimpleNamespace(predict=lambda x: np.asarray(values))

    exact = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    models = dict(
        candidate_frame=reg([-4, 2, 5, 1, -1, 1]),
        x_um=reg([100] * 6),
        y_um=reg([0] * 6),
        z_um=reg([55] * 6),
        exact=SimpleNamespace(predict_proba=lambda x: np.column_stack([1 - exact, exact])),
    )
    baseline, original = apply_offsets(events, features, models, frame + 2)
    out, audit = apply_offsets(events, features, models, frame + 2, blend_velocity=True)
    assert "velocity_blend" not in original
    assert audit["velocity_blend"] == dict(
        weight=0.25, child=4, parents=1, step=1, speed_limit_um_per_frame=350.0, capped=1
    )
    # First row clips to the observation, second is protected, third reaches the last frame.
    assert (out.candidate_frame - frame).tolist() == [0, 0, 2, 1, -1, 1]
    # The fourth uses a 1:8 volume ratio. The fifth travels 120 µm in three frames.
    np.testing.assert_allclose(out.x_um - 1000.0, [75.0, 75.0, 85.0, 97.5, 65.0, 162.5])
    np.testing.assert_allclose(out.y_um - 300.0, [0.0, 0.0, 20.0, 0.0, 0.0, 0.0])
    unchanged = out.columns.difference(["x_um", "y_um", "offset_xy_weight"])
    pd.testing.assert_frame_equal(out[unchanged], baseline[unchanged], check_exact=True)
    for key, message in [("raw_small", "diameters"), ("raw_lag", "lag"), ("raw_step_y", "displacement")]:
        with pytest.raises(ValueError, match=message):
            apply_offsets(events, features.assign(**{key: np.nan}), models, frame + 2, blend_velocity=True)


def test_velocity_blend_requires_an_offset_model():
    model = SimpleNamespace(offsets=None)
    with pytest.raises(ValueError, match="learned offsets"):
        TripletDetector.predict(model, None, scene_id=0, calibration=CALIBRATION, blend_velocity=True)


def test_learned_frame_classifier_and_regressors_are_checked_on_reload(tmp_path):
    n = 80
    f = pd.DataFrame(dict(q_prior=np.linspace(0.05, 0.95, n), speed=np.tile([1.0, 4.0], n // 2)))
    events = pd.DataFrame(dict(candidate_frame=100 + np.arange(n) * 40, x_um=1.0, y_um=0.0, z_um=0.0))
    truth = events.rename(columns={"candidate_frame": "frame"}).copy()
    truth.loc[::2, "frame"] += 2
    sample = offset_targets(events, f, truth, 1.0)
    with threadpool_limits(1):
        models = fit_offsets([SimpleNamespace(features=f, offsets=sample)])
        config = save_offsets(tmp_path, models)
        loaded = load_offsets(tmp_path, config, list(f))
        for key in loaded:
            np.testing.assert_array_equal(models[key].predict(f), loaded[key].predict(f))
        assert loaded["exact"].predict_proba(f)[1, 1] > 0.5
        with pytest.raises(ValueError, match="order"):
            load_offsets(tmp_path, config, list(f)[::-1])
        with pytest.raises(ValueError, match="checksum"):
            load_offsets(tmp_path, config | dict(weights_sha256="bad"), list(f))
        with pytest.raises(ValueError, match="recipe"):
            load_offsets(tmp_path, config | dict(recipe={}), list(f))


def test_end_to_end_learned_offsets_nested_folds_and_single_class_fallback(tmp_path):
    fixture = runpy.run_path(str(Path(__file__).with_name("test_triplets.py")))
    project = fixture["make_project"](tmp_path)
    model = tmp_path / "fit"
    assert (
        main(
            [
                "train-triplets",
                "--project",
                str(project),
                "--learn-offsets",
                "--save-fold-models",
                "--output",
                str(model),
                "--cpu-threads",
                "1",
                "--measurement-first-plane-um",
                "74900",
                "--event-origin-um",
                "74900",
            ]
        )
        == 0
    )
    detector = TripletDetector(model)
    assert detector.config["schema"] == "ra3d.triplets.v4"
    assert detector.offsets["exact"] is True
    for scene in range(3):
        f = TripletDetector(model / f"folds/scene{scene}")
        assert f.config["training_scenes"] == [k for k in range(3) if k != scene]
        for key, info in f.config["scenes"].items():
            assert info["motion"]["offset_rows"] > 0
            assert info["motion"]["initial_training_scenes"] == [
                k for k in range(3) if k not in (scene, int(key))
            ]
        obs = read_table(tmp_path / f"raw-{scene}.parquet")
        p, audit = f.predict(obs, scene_id=scene, calibration=CALIBRATION, cpu_threads=1)
        pd.testing.assert_frame_equal(p, read_table(model / f"folds/scene{scene}.parquet"), check_exact=True)
        assert audit["learned_offsets"]["protected_frames"] == len(p)
        assert p.child_frame.equals(p.candidate_frame_raw)
        assert p.candidate_frame.equals(p.child_frame)
    with pytest.raises(ValueError, match="automatically"):
        detector.predict(obs, scene_id=scene, calibration=CALIBRATION, refine_position=True)
    empty, _ = detector.predict(obs.iloc[:1], scene_id=scene, calibration=CALIBRATION, cpu_threads=1)
    assert empty.empty and "child_frame" in empty
    empty, audit = detector.predict(
        obs.iloc[:1], scene_id=scene, calibration=CALIBRATION, cpu_threads=1, blend_velocity=True
    )
    assert empty.empty and audit["learned_offsets"]["velocity_blend"]["child"] == 0
    revised, audit = detector.predict(
        obs, scene_id=scene, calibration=CALIBRATION, cpu_threads=1, blend_velocity=True
    )
    unmodified, _ = detector.predict(obs, scene_id=scene, calibration=CALIBRATION, cpu_threads=1)
    stable = revised.columns.difference(["x_um", "y_um", "offset_xy_weight"])
    pd.testing.assert_frame_equal(revised[stable], unmodified[stable], check_exact=True)
    assert audit["learned_offsets"]["velocity_blend"]["weight"] == 0.25
    write_json({k: v for k, v in detector.config.items() if k != "offsets"}, model / "triplets.json")
    with pytest.raises(ValueError, match="offset configuration"):
        TripletDetector(model)
