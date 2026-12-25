"""End-to-end numerical check of image training with a completely omitted recording."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import main
from ra3d.config import IMAGE_FEATURES, KEY_COLUMNS, Units, paper_recipe
from ra3d.features import generate_candidates
from ra3d.io import sha256, write_json, write_table
from ra3d.event_projection import EventProjection
from ra3d.workflow import selected_gate


def make_project(root):
    tracks = pd.read_parquet(Path(__file__).parent / "fixtures/paper_tracks.parquet")
    wide = generate_candidates(tracks, Units())
    # A mock bank exercises row selection. Its measurements are not a benchmark.
    bank = wide[KEY_COLUMNS].assign(**{column: 0 for column in IMAGE_FEATURES})
    bank["skipped_pre_frames"] = 9
    gated = wide.loc[selected_gate(wide)]
    truth = gated.iloc[[0, -1]][["candidate_frame", "x_um", "y_um", "z_um"]].rename(
        columns={"candidate_frame": "frame"}
    )
    truth = truth.assign(collision_event_id=np.arange(len(truth)), parent1_id=1, parent2_id=2, child_id=3)
    items = []
    for s in (11, 19, 47, 65, 999):
        folder = root / f"scene{s}"
        item = dict(id=s, split="validation" if s == 999 else "train", exhaustive_truth=True)
        for key, data in (
            ("tracks", tracks),
            ("candidate_tracks", tracks),
            ("image_bank", bank),
            ("truth", truth),
        ):
            path = folder / (key + ".parquet")
            item[key] = str(path)
            if s != 999:
                write_table(data, path)
        mapping = folder / "identity.csv"
        item["mapping"] = str(mapping)
        if s not in (65, 999):
            mapping.write_text("frame,observed_track_id,source_particle_id\n")
        items.append(item)
    return write_json({"schema_version": 1, "scenes": items}, root / "project.yaml")


def test_omitted_image_recording_and_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import cross_validate_images as api

    project = make_project(tmp_path)
    projection = EventProjection(74900, 74900, True)
    scenes = api.image_scenes(project, projection)
    assert list(scenes) == [11, 19, 47, 65]
    names = api.model_names(["motion", "timing"], projection)
    with pytest.raises(ValueError, match="timing"):
        api.model_names(["motion"], projection)
    assert names == ["image", "motion", "timing", "projected"]
    original = (api.prepare_training, api.fit_staged)
    parameters = {"max_iter": 2, "min_samples_leaf": 1}
    recipe = paper_recipe()
    recipe["residual_model"].update(max_iter=2, min_samples_leaf=1)
    recipe["epochs"] = 1
    monkeypatch.setattr(
        api, "prepare_training", lambda *a, **kw: original[0](*a, parameters=parameters, **kw)
    )
    monkeypatch.setattr(
        api, "fit_staged", lambda *a, **kw: original[1](*a, parameters=parameters, recipe=recipe, **kw)
    )
    folder = tmp_path / "output"
    args = (scenes, 65, folder, sha256(project), names, projection, "cpu", 1)
    with pytest.raises(ValueError, match="Only training"):
        api.run_fold(scenes, 999, *args[2:], False)
    api.run_fold(*args, False)
    dest = folder / "hold-65"
    result = json.loads((dest / "fold.json").read_text())
    assert set(result["models"]) == set(names)
    assert result["training_scenes"] == [11, 19, 47]
    assert set(result["inputs"]["65"]) == {"tracks", "candidate_tracks", "image_bank"}
    assert not (dest / "prepared/train/scene65").exists()
    assert "scene65" not in (dest / "training.json").read_text()
    assert (dest / "cutoffs.json").stat().st_mtime_ns <= (dest / "image/run/run.json").stat().st_mtime_ns
    timing = pd.read_parquet(dest / "timing/run/predictions.parquet")
    projected = pd.read_parquet(dest / "projected/run/predictions.parquet")
    assert len(timing) > 0 and timing.synth_seed.eq(65).all()
    for k in ["score", "review_rank", "candidate_frame"]:
        assert timing[k].equals(projected[k])
    # Both integrated routes must agree with the standalone projection, including ranking.
    spec = scenes[65]
    shared = [
        "--tracks",
        str(spec["tracks"]),
        "--candidate-tracks",
        str(spec["candidate_tracks"]),
        "--measurement-first-plane-um",
        "74900",
        "--event-origin-um",
        "74900",
        "--blend-xy",
        "--cpu-threads",
        "1",
    ]
    out = tmp_path / "direct"
    command = [
        "infer",
        "--model",
        str(dest / "image/model"),
        "--image-bank",
        str(spec["image_bank"]),
        "--scene-id",
        "65",
        "--output",
        str(out),
        *shared,
    ]
    assert main(command) == 2
    assert main([*command, "--reranker", str(dest / "motion/model")]) == 2
    assert main([*command, "--reranker", str(dest / "timing/model")]) == 0
    audit = json.loads((out / "run.json").read_text())["audit"]
    assert audit["projection"] == projection.audit(projected)
    again = tmp_path / "reranked.parquet"
    assert (
        main(
            [
                "rerank",
                "--predictions",
                str(dest / "image/run/predictions.parquet"),
                "--model",
                str(dest / "timing/model"),
                "--output",
                str(again),
                *shared,
            ]
        )
        == 0
    )
    for file in (out / "predictions.parquet", again):
        pd.testing.assert_frame_equal(pd.read_parquet(file), projected, check_like=True, check_exact=True)
    api.run_fold(*args, True)
    with pytest.raises(FileExistsError):
        api.run_fold(*args, False)
    with pytest.raises(ValueError, match="Changed inputs"):
        api.run_fold(*args[:-1], 2, True)
    with pytest.raises(ValueError, match="share"):
        spec = json.loads(project.read_text())
        spec["scenes"][1]["image_bank"] = spec["scenes"][0]["image_bank"]
        api.image_scenes(write_json(spec, tmp_path / "bad.json"), projection)
