"""Only calibrated, completely omitted image folds may support a development comparison."""

from pathlib import Path

import pandas as pd
import pytest

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import write_json


def test_velocity_comparison_replays_omitted_model_and_rejects_rank_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare_triplets as api

    scenes = [15, 16, 17, 18]
    before = pd.DataFrame(
        dict(candidate_frame=[7, 8], score=[0.8, 0.4], x_um=1.0, y_um=2.0, offset_xy_weight=0.5)
    )
    after = before.assign(x_um=3.0, y_um=4.0, offset_xy_weight=0.7)
    sources = dict(child=1, parents=0, step=1)
    raw = object()

    class Detector:
        def predict(self, tracks, **kwargs):
            assert tracks is raw and kwargs["scene_id"] == 15 and kwargs["blend_velocity"]
            return after, dict(learned_offsets=dict(velocity_blend=sources))

    def load(root, scene, manifest):
        assert scenes == manifest["training_scenes"] and scene == 15
        return Detector()

    monkeypatch.setattr(api.TripletDetector, "from_fold", load)
    monkeypatch.setattr(api, "read_tracks", lambda path: raw)
    args = (
        Path("model"),
        15,
        dict(training_scenes=scenes, scenes={"15": {"fold": {"model_sha256": "fold-15"}}}),
        "raw",
        before,
        DepthCalibration(0, 0),
        Units(),
        2,
    )
    rows, details = api._fold_predictions(*args, blend_velocity=True)
    assert rows.equals(after) and details["velocity_blend"] == sources
    assert details["fold_model_sha256"] == "fold-15"
    after.loc[0, "score"] += 1e-12
    with pytest.raises(ValueError, match="scores in scene 15"):
        api._fold_predictions(*args, blend_velocity=True)
    with pytest.raises(ValueError, match="CPU threads"):
        api.compare(None, None, None, None, cpu_threads=0)


def test_training_rank_comparison_checks_omitted_scene_and_source_model(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare_triplets as api

    scenes = [42, 43, 44]
    data = dict(metrics=dict(blend_training_ranks={"event_ap": 0.72}), folds={})
    for s in scenes:
        data["folds"][str(s)] = dict(
            training_ranks=f"file-{s}",
            model_sha256=f"model-{s}",
            rank_reference=dict(
                model_sha256=f"model-{s}", rows_by_scene={str(k): 10 for k in scenes if k != s}
            ),
        )
    assert api._training_ranks(data, scenes) == {"event_ap": 0.72}
    ref = data["folds"]["42"]["rank_reference"]
    ref["rows_by_scene"]["42"] = 10
    with pytest.raises(ValueError, match="scene 42"):
        api._training_ranks(data, scenes)
    del ref["rows_by_scene"]["42"]
    ref["model_sha256"] = "model-43"
    with pytest.raises(ValueError, match="scene 42"):
        api._training_ranks(data, scenes)
    with pytest.raises(ValueError, match="compare-rank-reference"):
        api._training_ranks(dict(metrics={}), scenes)
    with pytest.raises(ValueError, match="requires --projection"):
        api.compare(None, None, None, tmp_path, image_folds=tmp_path, training_ranks=True)


def test_image_baseline_checks_calibration_fold_membership_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare_triplets as api
    import cross_validate_images as images

    calibration = DepthCalibration(74900, 74900)
    project = write_json({}, tmp_path / "inputs.json")
    ids = [1, 2, 3, 4]
    measured = {str(k): dict(predictions_sha256=f"p{k}", inner_threshold=k / 10) for k in ids}
    measured["1"]["inner_threshold"] = None
    summary = dict(
        projection=dict(**vars(calibration), blend_xy=True),
        models=dict(image={}, timing={}, projected=dict(per_scene=measured)),
    )
    monkeypatch.setattr(images, "image_scenes", lambda *args: dict.fromkeys(ids))
    monkeypatch.setattr(images, "pool", lambda *args: summary)
    for k in ids:
        folder = tmp_path / f"hold-{k}"
        for record in ("image/model/training_audit.json", "timing/model/reranker.json", "inner/folds.json"):
            write_json(dict(training_scenes=[i for i in ids if i != k]), folder / record)
        write_json(
            dict(inputs={str(k): dict(candidate_tracks=f"raw{k}")}, truth_sha256=f"t{k}"),
            folder / "fold.json",
        )
    folds, metrics, thresholds = api._image_baseline(project, tmp_path, summary, calibration)
    assert folds["3"] == dict(projected="p3", raw="raw3", truth="t3")
    assert metrics == summary["models"]["projected"]
    assert thresholds["1"] is None and thresholds["3"] == {"threshold": 0.3}
    with pytest.raises(ValueError, match="same depth"):
        api._image_baseline(project, tmp_path, summary, DepthCalibration(64900, 74900))
    with pytest.raises(ValueError, match="projected contact"):
        api._image_baseline(project, tmp_path, dict(summary, projection=None), calibration)
    with pytest.raises(ValueError, match="differs"):
        api._image_baseline(project, tmp_path, dict(summary, stale=True), calibration)
    write_json(dict(training_scenes=ids), tmp_path / "hold-2/timing/model/reranker.json")
    with pytest.raises(ValueError, match="did not omit"):
        api._image_baseline(project, tmp_path, summary, calibration)
    with pytest.raises(ValueError, match="either"):
        api.compare(project, tmp_path, tmp_path, tmp_path, image_folds=tmp_path)
