"""Verify the separate preparation, model fits and operating points in the outer validation example."""

import json
from pathlib import Path
import runpy

import pandas as pd
import pytest

from ra3d.io import sha256, write_json, write_table


api = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "cross_validate_tracks.py"))


def sample_project(tmp_path):
    spec = []
    for s in [4, 11, 28, 53, 67]:
        spec.append(
            dict(
                id=s,
                split="validation" if s == 67 else "train",
                exhaustive_truth=True,
                mapping=f"identity{s}",
                tracks=f"smooth{s}",
                candidate_tracks=f"raw{s}",
                truth=f"truth{s}.csv",
            )
        )
        if s != 67:
            pd.DataFrame(dict(frame=[100], x_um=[1.0], y_um=[2.0], z_um=[3.0])).to_csv(
                tmp_path / f"truth{s}.csv", index=False
            )
    project = tmp_path / "test.yaml"
    write_json({"schema_version": 1, "scenes": spec}, project)
    return project


@pytest.mark.parametrize("fewer_trees", [True, False])
def test_fresh_preparation_excludes_every_held_out_path_and_tracks_inner_thresholds(
    tmp_path, monkeypatch, fewer_trees
):
    project = sample_project(tmp_path)
    digest = sha256(project)
    recipes = ["fast", "refined-fast"]
    scenes = api["development_scenes"](project, recipes)
    assert set(scenes) == {4, 11, 28, 53}
    active = {}
    seen = []

    def prepare(project_path, out, **kwargs):
        spec = json.loads(project_path.read_text())
        active["training"] = [s["id"] for s in spec["scenes"]]
        assert len(active["training"]) == 3 and 67 not in active["training"]
        assert kwargs["trajectory_only"] and kwargs["fewer_trees"] is fewer_trees
        return {"training_scenes": active["training"], "validation_scenes": []}

    def fit(root, model, **kwargs):
        assert kwargs["prepared"] and kwargs["validate"]
        return {
            "training_scenes": active["training"],
            "development_conditional_on_prepared_static_scores": {
                "trajectory": {"first_at_90": {"threshold": 0.7}}
            },
        }

    def infer(tracks, model, target, **kwargs):
        s = kwargs["scene_id"]
        assert set(active["training"]) == set(scenes) - {s}
        assert tracks.name == f"smooth{s}" and kwargs["candidate_tracks"].name == f"raw{s}"
        seen.append(s)
        row = dict(candidate_frame=[100], x_um=[1.0], y_um=[2.0], z_um=[3.0], score=[0.69 if s == 4 else 0.7])
        write_table(pd.DataFrame(row), target / "predictions.parquet")
        return {"rows": 1, "model_sha256": "example"}

    run = api["run_fold"]
    for key, value in [("prepare_training", prepare), ("train_track_model", fit), ("infer_tracks", infer)]:
        monkeypatch.setitem(run.__globals__, key, value)
    for held in scenes:
        run(scenes, held, recipes, tmp_path, digest, 1, fewer_trees=fewer_trees)
    assert seen == [4, 4, 11, 11, 28, 28, 53, 53]
    report = api["summarize"](scenes, recipes, tmp_path, digest, fewer_trees=fewer_trees)
    assert report["fewer_trees"] is fewer_trees
    with pytest.raises(ValueError, match="different inputs"):
        api["summarize"](scenes, recipes, tmp_path, digest, fewer_trees=not fewer_trees)
    assert set(report["models"]) == set(recipes)
    for model in report["models"].values():
        assert model["event_ap"] == model["strict_3d"]["event_ap"] == 1.0
        assert model["locked"]["matched_events"] == 3
        assert model["locked"]["recall"] == 0.75
        assert model["locked"]["precision"] == 1.0
    with pytest.raises(FileExistsError):
        run(scenes, 4, recipes, tmp_path, digest, 1)
    with pytest.raises(ValueError, match="Only training"):
        run(scenes, 67, recipes, tmp_path, digest, 1)
    (tmp_path / "hold-4" / "fast" / "run" / "predictions.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Modified predictions"):
        api["summarize"](scenes, recipes, tmp_path, digest, fewer_trees=fewer_trees)


def test_outer_validation_refuses_reused_inputs_and_too_few_scenes(tmp_path):
    project = sample_project(tmp_path)
    cfg = json.loads(project.read_text())
    cfg["scenes"][0]["candidate_tracks"] = cfg["scenes"][1]["tracks"]
    write_json(cfg, project)
    with pytest.raises(ValueError, match="share"):
        api["development_scenes"](project, ["fast"])
    cfg["scenes"].pop(0)
    write_json(cfg, project)
    with pytest.raises(ValueError, match="four"):
        api["development_scenes"](project, ["fast"])


def test_no_threshold_when_inner_recall_is_insufficient():
    curve = pd.DataFrame(
        [dict(threshold=0.2, truth_events=10, matched_events=6, predicted_events=8, recall=0.6)]
    )
    assert api["first_at_90"](curve) is None
    assert api["operating_point"](curve, None) is None
    assert api["operating_point"](curve, 0.2)["predicted_events"] == 8
    assert api["operating_point"](curve, 0.3)["predicted_events"] == 0
