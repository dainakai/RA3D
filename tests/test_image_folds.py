"""Exercise the complete custom image OOF and motion fit on a tiny numerical fixture."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import main
from ra3d.config import Units, paper_recipe
from ra3d.image_folds import cross_fit_images, load_image_folds
from ra3d.io import write_json, write_table
from ra3d.rerank import load_reranker
from ra3d.training import fit_staged
from ra3d.workflow import load_prepared


def project(root):
    data = Path(__file__).parent / "fixtures"
    tracks = pd.read_parquet(data / "paper_tracks.parquet")
    rows = pd.read_parquet(data / "paper_candidates.parquet")
    positive = np.arange(len(rows)) % 2 == 0
    truth = (
        rows.loc[positive, ["candidate_frame", "x_um", "y_um", "z_um"]]
        .rename(columns={"candidate_frame": "frame"})
        .reset_index(drop=True)
    )
    truth["collision_event_id"] = np.arange(len(truth))
    seeds = [11, 19, 47]
    info = {
        "training_scenes": seeds,
        "validation_scenes": [999],
        "trajectory_only": False,
        "upstream_selection": "leave_one_training_scene_out",
        "scenes": {},
    }
    for s in seeds:
        remaining = [t for t in seeds if t != s]
        info["scenes"][s] = {
            "split": "train",
            "units": vars(Units()),
            "stage1_training_scenes": remaining,
            "static_training_scenes": remaining,
            "separate_candidate_tracks": True,
        }
        table = rows.assign(
            synth_seed=s,
            spatial_positive=positive,
            identity_training_selected=positive,
            identity_event_factor=positive.astype(float),
            assigned_truth_index=np.where(positive, np.arange(len(rows)) // 2, -1),
            matched_truth_event_id=np.where(positive, np.arange(len(rows)) // 2, -1),
        )
        directory = root / f"train/scene{s}"
        for stage in ("stage1", "static", "full"):
            write_table(table, directory / f"{stage}.parquet")
        for stage in ("tracks", "candidate_tracks"):
            write_table(tracks, directory / f"{stage}.parquet")
        write_table(truth, directory / "truth.parquet")
    # No validation files at all. Any attempt to read one is a test failure.
    write_json(info, root / "prepared.json")
    return seeds


def test_image_folds_replay_and_custom_context_model(tmp_path):
    root, model, folds, result = (tmp_path / key for key in ("data", "model", "folds", "context"))
    seeds = project(root)
    stages, manifest = load_prepared(root)
    recipe = paper_recipe()
    recipe["residual_model"].update(max_iter=2, min_samples_leaf=1)
    recipe["epochs"] = 1
    fit_staged(
        stages,
        model,
        recipe=recipe,
        cpu_threads=1,
        parameters={"max_iter": 2, "min_samples_leaf": 1},
        source_manifest=manifest,
    )
    argv = [
        "cross-fit-images",
        "--prepared",
        str(root),
        "--model",
        str(model),
        "--output",
        str(folds),
        "--cpu-threads",
        "1",
    ]
    assert main(argv) == 0
    original = json.loads((folds / "folds.json").read_text())
    assert original["training_scenes"] == seeds
    assert not any("validation" in path for path in original["training_files"])
    for held in seeds:
        meta = original["folds"][str(held)]
        assert meta["training_scenes"] == [s for s in seeds if s != held]
        assert meta["events"] > 0
        p = pd.read_parquet(folds / f"scene{held}/predictions.parquet")
        assert p.synth_seed.eq(held).all() and "identity_training_selected" not in p
    pairs = list((folds / "cache").glob("nested_*.json"))
    assert len(pairs) == 3
    for path in pairs:
        audit = json.loads(path.read_text())
        assert set(audit["training_scenes"]) == set(seeds) - set(audit["excluded_scenes"])
        assert len(audit["scores"]) == 2
    # Removing the final marker simulates interruption after all fold tables were written.
    (folds / "folds.json").unlink()
    messages = []
    resumed = cross_fit_images(root, model, folds, cpu_threads=1, progress=messages.append)
    assert sum(x.get("resumed", False) for x in messages) == 6
    assert set(resumed["training_scenes"]) == set(seeds)
    assert main(argv) == 0
    assert (
        main(
            [
                "train-reranker",
                "--prepared",
                str(root),
                "--image-folds",
                str(folds),
                "--event-context",
                "--validate",
                "--cpu-threads",
                "1",
                "--output",
                str(result),
            ]
        )
        == 0
    )
    config = json.loads((result / "reranker.json").read_text())
    assert config["source"] == "prepared_image_folds"
    assert config["training_scenes"] == seeds and not any("validation" in f for f in config["training_files"])
    assert set(config["development_conditional_on_prepared_proposals"]) == {"image", "corrected", "context"}
    assert load_reranker(result)["ranker"].n_features_in_ == 361
    # Mismatched model, cached scores and output predictions cannot be mixed on resume.
    marker = folds / "folds.json"
    marker.unlink()
    outer = model / "oof_11.npy"
    before = outer.read_bytes()
    np.save(outer, np.zeros(8))
    with pytest.raises(ValueError, match="OOF base scores disagree"):
        cross_fit_images(root, model, folds, cpu_threads=1)
    outer.write_bytes(before)
    path = folds / "cache/nested_outer11_seed19.npy"
    saved = path.read_bytes()
    path.write_bytes(saved + b"changed")
    with pytest.raises(ValueError, match="nested score checkpoint"):
        cross_fit_images(root, model, folds, cpu_threads=1)
    path.write_bytes(saved)
    write_json(original, marker)
    changed = folds / "scene11/predictions.parquet"
    with changed.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="Inconsistent predictions"):
        load_image_folds(root, folds)


def test_custom_folds_reject_training_on_the_scored_scene(tmp_path):
    root = tmp_path / "data"
    project(root)
    metadata = root / "prepared.json"
    data = json.loads(metadata.read_text())
    data["scenes"]["11"]["static_training_scenes"].append(11)
    write_json(data, metadata)
    with pytest.raises(ValueError, match="out-of-fold"):
        cross_fit_images(root, tmp_path / "no-model", tmp_path / "out")
    assert main(["train-reranker", "--prepared", str(root), "--output", str(tmp_path / "unused")]) == 2
