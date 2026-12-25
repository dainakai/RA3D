"""Scene-excluded image proposals for fitting a separate motion model on custom data."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from ._core.context import context_frame
from ._core.relation import fit_model as fit_relation
from .cascade import ensemble_scores, predict_full
from .config import ENHANCED_FEATURES, Units
from .io import read_table, sha256, write_json, write_table
from .training import TrainingCheckpoint, fit_residuals, nested_base_scores

_SCHEMA = "ra3d.image-folds.v1"
_STAGES = ("stage1", "static", "full", "truth")


def _project(root):
    """Hash training files only. Never open an acquisition, label or track from validation."""
    root = Path(root)
    info = json.loads((root / "prepared.json").read_text())
    seeds = info["training_scenes"]
    if any(type(s) is not int for s in seeds):
        raise ValueError("Training scene IDs must be integers")
    seeds = sorted(seeds)
    if (
        info.get("trajectory_only") is not False
        or info.get("upstream_selection") != "leave_one_training_scene_out"
    ):
        raise ValueError("Use a full project from prepare-training with scene-wise selection")
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or set(seeds).intersection(info["validation_scenes"]):
        raise ValueError("Expected at least three distinct training scenes separate from validation")
    stages, files, units = {}, {"prepared.json": sha256(root / "prepared.json")}, {}
    for seed in seeds:
        spec = info["scenes"][str(seed)]
        if spec["split"] != "train" or any(
            sorted(spec[key]) != [s for s in seeds if s != seed]
            for key in ("stage1_training_scenes", "static_training_scenes")
        ):
            raise ValueError(f"Expected out-of-fold upstream selection in scene {seed}")
        units[seed] = Units(**spec["units"])
        directory = Path("train") / f"scene{seed}"
        for stage in _STAGES:
            path = directory / f"{stage}.parquet"
            stages[str(path)] = sha256(root / path)
        for name in ["tracks", "candidate_tracks"]:
            if name == "candidate_tracks" and not spec.get("separate_candidate_tracks"):
                continue
            path = directory / f"{name}.parquet"
            if not (root / path).is_file():
                raise ValueError(f"Missing {path}. Rebuild this project with prepare-training")
            files[str(path)] = sha256(root / path)
    return seeds, units, stages, {**stages, **files}


def _training_recipe(model, seeds, stages):
    """Require the original local training workspace, including its outer-fold checkpoints."""
    config = json.loads((model / "model.json").read_text())
    audit = config["provenance"]
    identity = json.loads((model / "checkpoints/identity.json").read_text())
    inputs = identity["inputs"]
    if hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() != identity["sha256"]:
        raise ValueError("The image training checkpoint identity has changed")
    if (
        config.get("schema_version") != 1
        or config.get("sklearn_version") != sklearn.__version__
        or config.get("features") != ENHANCED_FEATURES
        or audit.get("training_scenes") != seeds
        or audit.get("source_manifest") != stages
        or audit.get("base_score_reuse") is not False
        or inputs.get("scenes") != seeds
        or inputs.get("source_manifest") != stages
        or inputs.get("reused_oof") is not None
        or {**inputs["recipe"], "device": "cpu"} != config["recipe"]
    ):
        raise ValueError("Use a matching local train --prepared run with freshly computed OOF scores")
    for held in seeds:
        expected = [s for s in seeds if s != held]
        if audit["stages"].get(f"outer_{held}", {}).get("training_scenes") != expected:
            raise ValueError(f"Unexpected base training scenes for fold {held}")
    return config["recipe"], inputs["parameters"]


def _outer_scores(model, held, frame):
    """Validate row order and assignment by replaying only the three held-out classifiers."""
    score = np.load(model / f"oof_{held}.npy", allow_pickle=False)
    learners = []
    for state in (269723, 269724, 269725):
        saved = TrainingCheckpoint.load_tree(model / f"checkpoints/outer_{held}_{state}.skops")
        tree = saved["model"]
        if list(tree.feature_names_in_) != ENHANCED_FEATURES or tree.random_state != state:
            raise ValueError(f"Unexpected base classifier for scene {held}")
        learners.append(tree)
    if not np.array_equal(ensemble_scores(learners, frame), score):
        raise ValueError(f"OOF base scores disagree with the saved fold classifiers for {held}")
    return score


def _validate_fold(record, directory, seeds, held):
    if (
        record["held_out"] != held
        or record["training_scenes"] != [s for s in seeds if s != held]
        or record["predictions_sha256"] != sha256(directory / "predictions.parquet")
    ):
        raise ValueError(f"Inconsistent predictions or training scenes for image fold {held}")


def cross_fit_images(prepared, model, output, *, device="cpu", cpu_threads=4, progress=None):
    """Omit each scored scene from image, attention and residual fits using fixed upstream tables."""
    root, model, output = Path(prepared), Path(model), Path(output)
    seeds, _, stages, files = _project(root)
    recipe, parameters = _training_recipe(model, seeds, stages)
    recipe = {**recipe, "device": device}
    if output.exists() and any(output.iterdir()) and not (output / "cache/identity.json").is_file():
        raise FileExistsError("Choose an empty image-fold directory or resume a matching run")
    source = {
        "schema": _SCHEMA,
        "training_scenes": seeds,
        "training_files": files,
        "model_sha256": sha256(model / "model.json"),
        "sklearn_version": sklearn.__version__,
    }
    identity = {**source, "recipe": recipe, "parameters": parameters, "cpu_threads": cpu_threads}
    cache = TrainingCheckpoint(output / "cache", identity)
    if (output / "folds.json").exists():
        load_image_folds(root, output)
        report = json.loads((output / "folds.json").read_text())
        if any(report.get(k) != v for k, v in source.items()):
            raise ValueError("The completed image folds came from a different training run")
        return report
    full, truths = {}, {}
    for s in seeds:
        path = root / f"train/scene{s}"
        full[s] = read_table(path / "full.parquet")
        truths[s] = read_table(path / "truth.parquet")
        if full[s].empty or not full[s].synth_seed.eq(s).all():
            raise ValueError(f"Unexpected full-table scene ID for {s}")
    emit = progress or (lambda msg: None)
    torch.set_num_threads(cpu_threads)
    if torch.device(device).type == "cuda":
        torch.cuda.set_device(torch.device(device))
    folds = {}
    with threadpool_limits(limits=cpu_threads):
        scores = {}
        for held in seeds:
            scores[held] = _outer_scores(model, held, full[held])
            emit({"stage": "verified_outer_scores", "held_out": held})
        nested_base_scores(full, cache.directory, parameters=parameters, progress=progress, resume=True)
        for held in seeds:
            directory = output / f"scene{held}"
            marker = directory / "fold.json"
            if marker.is_file():
                folds[held] = json.loads(marker.read_text())
                _validate_fold(folds[held], directory, seeds, held)
                emit({"stage": "image_fold", "held_out": held, "resumed": True})
                continue
            training = [s for s in seeds if s != held]
            contexts = [
                context_frame(
                    full[s], np.load(cache.directory / f"nested_outer{held}_seed{s}.npy", allow_pickle=False)
                )
                for s in training
            ]
            relation, mean, std, audit = fit_relation(contexts, recipe)
            residuals = fit_residuals(full, truths, training, recipe["residual_model"])
            fold = {
                "relation_model": relation,
                "relation_mean": mean,
                "relation_std": std,
                "residual_models": residuals,
                "recipe": recipe,
            }
            p, policy = predict_full(full[held], fold, scene_id=held, base_scores=scores[held])
            path = write_table(p, directory / "predictions.parquet")
            folds[held] = {
                "held_out": held,
                "training_scenes": training,
                "predictions_sha256": sha256(path),
                "oof_sha256": sha256(model / f"oof_{held}.npy"),
                "events": len(p),
                "relation": audit,
                "policy": policy,
            }
            write_json(folds[held], marker)
            emit({"stage": "image_fold", "held_out": held, "events": len(p)})
            del contexts, relation, residuals, fold
            gc.collect()
    result = {**source, "folds": folds}
    write_json(result, output / "folds.json")
    return result


def load_image_folds(prepared, directory, *, require_raw=False):
    """Verify a completed set of proposals against the corresponding training project."""
    directory = Path(directory)
    seeds, units, _, files = _project(prepared)
    manifest = directory / "folds.json"
    info = json.loads(manifest.read_text())
    if (
        info.get("schema") != _SCHEMA
        or info.get("sklearn_version") != sklearn.__version__
        or info.get("training_scenes") != seeds
        or info.get("training_files") != files
        or set(info["folds"]) != set(map(str, seeds))
    ):
        raise ValueError("Image folds and prepared training project differ")
    files["image_folds/folds.json"] = sha256(manifest)
    for seed in seeds:
        if require_raw and f"train/scene{seed}/candidate_tracks.parquet" not in files:
            raise ValueError(f"Context reranking needs raw candidate_tracks in scene {seed}")
        record = info["folds"][str(seed)]
        _validate_fold(record, directory / f"scene{seed}", seeds, seed)
        files[f"image_folds/scene{seed}/predictions.parquet"] = record["predictions_sha256"]
    return seeds, units, files
