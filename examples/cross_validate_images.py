"""Refit the image cascade and event models from scratch for every omitted recording."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from cross_validate_tracks import development_scenes, summarize

from ra3d.acquisition import Acquisition
from ra3d.config import Units
from ra3d.event_projection import EventProjection
from ra3d.image_folds import cross_fit_images
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.rerank import load_reranker, rerank, train_reranker
from ra3d.tracks import read_tracks
from ra3d.training import fit_staged
from ra3d.workflow import infer, load_prepared, prepare_training

RERANKERS = {"motion": {}, "context": {"event_context": True}, "timing": {"contact_timing": True}}
RESULTS = "development_conditional_on_prepared_proposals"


def image_scenes(project, projection):
    """Check the training split only. A scene marked validation remains unopened."""
    scenes = development_scenes(project, ["timing-fast"])
    files = {}
    for scene, spec in scenes.items():
        if not (spec.get("image_bank") or spec.get("acquisition")):
            raise ValueError(f"Missing acquisition or image bank for scene {scene}")
        for name in ("image_bank", "acquisition"):
            if spec.get(name):
                path = spec[name].resolve()
                if files.setdefault(path, scene) != scene:
                    raise ValueError(f"Scenes {files[path]} and {scene} share a {name} file")
        if projection and spec.get("acquisition"):
            if (
                Acquisition.load(spec["acquisition"]).reconstruction_start_um
                != projection.measurement_first_plane_um
            ):
                raise ValueError(f"Check the first measurement plane for scene {scene}")
    return scenes


def model_names(rerankers, projection):
    if not rerankers or len(set(rerankers)) != len(rerankers) or not set(rerankers) <= RERANKERS.keys():
        raise ValueError("Choose distinct rerankers")
    if projection and "timing" not in rerankers:
        raise ValueError("This comparison projects the timing model. Include timing in --rerankers")
    names = ["image", *rerankers]
    if projection:
        names.append("projected")
    return names


def cutoff(stats):
    point = stats["first_at_90"]
    return None if point is None else point["threshold"]


def source_record(scenes, held, project_hash, names, projection, device, threads):
    if held not in scenes:
        raise ValueError("Only training recordings can be omitted")
    inputs = {}
    for s, spec in scenes.items():
        paths = ["candidate_tracks", "tracks", "acquisition", "image_bank"]
        if s != held:
            paths.extend(["truth", "mapping"])
        inputs[str(s)] = {k: sha256(spec[k]) for k in paths if spec.get(k)}
    return {
        "project_sha256": project_hash,
        "held_out": held,
        "training_scenes": [s for s in scenes if s != held],
        "inputs": inputs,
        "recipes": names,
        "projection": vars(projection) if projection else None,
        "device": device,
        "cpu_threads": threads,
    }


def train_fold(folder, scenes, source, progress):
    """The deployment and nested proposal models see only this fold's training recordings."""
    train = source["training_scenes"]
    common = dict(cpu_threads=source["cpu_threads"], device=source["device"], progress=progress)
    project = folder / "training.json"
    prepared = folder / "prepared"
    model = folder / "image/model"
    folds = folder / "inner"
    if not (prepared / "prepared.json").exists():
        write_json({"schema_version": 1, "scenes": [scenes[s] for s in train]}, project)
        prepare_training(project, prepared, **common)
    info = json.loads((prepared / "prepared.json").read_text())
    if info["training_scenes"] != train or info["validation_scenes"]:
        raise ValueError("Unexpected recordings in image preparation")
    if not (model / "model.json").exists():
        stages, manifest = load_prepared(prepared)
        fit_staged(stages, model, source_manifest=manifest, **common)
        del stages
        gc.collect()
    inner = cross_fit_images(prepared, model, folds, **common)
    if inner["training_scenes"] != train:
        raise ValueError("Unexpected recordings in the inner image folds")
    training_files = dict(inner["training_files"])
    training_files["image_folds/folds.json"] = sha256(folds / "folds.json")
    for s, row in inner["folds"].items():
        training_files[f"image_folds/scene{s}/predictions.parquet"] = row["predictions_sha256"]
    points = {}
    for name in source["recipes"]:
        if name not in RERANKERS:
            continue
        out = folder / name / "model"
        manifest = out / "reranker.json"
        if not manifest.exists():
            train_reranker(
                prepared,
                out,
                source["cpu_threads"],
                image_folds=folds,
                validate=True,
                progress=progress,
                **RERANKERS[name],
            )
        fitted = json.loads(manifest.read_text())
        if (
            fitted["training_scenes"] != train
            or fitted.get("source") != "prepared_image_folds"
            or fitted["training_files"] != training_files
        ):
            raise ValueError(f"Unexpected training scenes or inputs for {name}")
        expected = {"motion": "v1", "context": "v2", "timing": "v3"}[name]
        if fitted["schema"] != "ra3d.motion." + expected:
            raise ValueError(f"Unexpected reranker schema for {name}")
        scores = fitted[RESULTS]
        image_threshold = cutoff(scores["image"])
        if points.setdefault("image", image_threshold) != image_threshold:
            raise ValueError("The rerankers use different image proposals")
        points[name] = cutoff(scores["motion" if name == "motion" else "context"])
    if "projected" in source["recipes"]:
        points["projected"] = points["timing"]
    return points


def score_fold(folder, spec, source, points, projection, progress):
    """Score the omitted acquisition once, then reuse its identical proposals for each reranker."""
    scene = source["held_out"]
    units = (
        Acquisition.load(spec["acquisition"]).units
        if spec.get("acquisition")
        else Units(**spec.get("units", {}))
    )
    image = folder / "image"
    model = image / "model"
    run = image / "run"
    if not (run / "run.json").exists():
        infer(
            spec["tracks"],
            model,
            run,
            candidate_tracks=spec["candidate_tracks"],
            scene_id=scene,
            acquisition=spec.get("acquisition"),
            image_bank=spec.get("image_bank"),
            units=units,
            device=source["device"],
            cpu_threads=source["cpu_threads"],
            progress=progress,
        )
    record = json.loads((run / "run.json").read_text())
    model_hash = sha256(model / "model.json")
    if (
        record["model_sha256"] != model_hash
        or record["scene_id"] != scene
        or record["input_tracks_sha256"] != sha256(spec["tracks"])
        or record["candidate_tracks_sha256"] != sha256(spec["candidate_tracks"])
    ):
        raise ValueError("Image run does not match the model or omitted recording")
    baseline = read_table(run / "predictions.parquet")
    if len(baseline) != record["rows"] or (len(baseline) and not baseline.synth_seed.eq(scene).all()):
        raise ValueError("Unexpected image prediction rows")
    tracks = read_tracks(spec["tracks"])
    raw = read_tracks(spec["candidate_tracks"])
    rows = {}
    with threadpool_limits(limits=source["cpu_threads"]):
        for name in source["recipes"]:
            path = folder / name / "run/predictions.parquet"
            row = {"model_sha256": model_hash, "inner_threshold": points[name]}
            if name in RERANKERS:
                directory = folder / name / "model"
                predictions = rerank(baseline, tracks, load_reranker(directory), units, candidate_tracks=raw)
                row["reranker_sha256"] = sha256(directory / "reranker.json")
                write_table(predictions, path)
            elif name == "projected":
                timing = read_table(folder / "timing/run/predictions.parquet")
                predictions = projection.from_tracks(timing, raw, units)
                row["reranker_sha256"] = rows["timing"]["reranker_sha256"]
                row["projection"] = projection.audit(predictions)
                write_table(predictions, path)
            else:
                predictions = baseline
            if len(predictions) != len(baseline):
                raise ValueError("Reranking must retain every image proposal")
            row.update(predicted_events=len(predictions), predictions_sha256=sha256(path))
            rows[name] = row
    return rows


def run_fold(scenes, held, output, project_hash, names, projection, device, threads, resume):
    source = source_record(scenes, held, project_hash, names, projection, device, threads)
    folder = output / f"hold-{held}"
    start = perf_counter()

    def progress(event):
        print(f"hold {held}  {perf_counter() - start:.1f} s  {event}", flush=True)

    if folder.exists():
        if not resume or not (folder / "source.json").is_file():
            raise FileExistsError(f"Choose a new output directory or resume an existing fold: {folder}")
        if json.loads((folder / "source.json").read_text()) != source:
            raise ValueError(f"Changed inputs or options for fold {held}")
        if (folder / "fold.json").exists():
            progress("already completed")
            return
    else:
        write_json(source, folder / "source.json")
    progress("preparing image cascade")
    points = train_fold(folder, scenes, source, progress)
    write_json(points, folder / "cutoffs.json")
    progress("scoring omitted recording")
    spec = scenes[held]
    rows = score_fold(folder, spec, source, points, projection, progress)
    write_json({**source, "models": rows, "truth_sha256": sha256(spec["truth"])}, folder / "fold.json")
    progress("finished")


def pool(scenes, output, project_hash, names, projection):
    for held in scenes:
        folder = output / f"hold-{held}"
        record = json.loads((folder / "fold.json").read_text())
        expected = source_record(
            scenes, held, project_hash, names, projection, record["device"], record["cpu_threads"]
        )
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Changed inputs, recipes or projection settings in fold {held}")
        points = json.loads((folder / "cutoffs.json").read_text())
        for name in names:
            row = record["models"][name]
            if row["inner_threshold"] != points[name] or row["model_sha256"] != sha256(
                folder / "image/model/model.json"
            ):
                raise ValueError("Changed score cutoff or image model")
            if name != "image":
                source = "timing" if name == "projected" else name
                if row["reranker_sha256"] != sha256(folder / source / "model/reranker.json"):
                    raise ValueError("Changed event model")
    report = summarize(scenes, names, output, project_hash)
    report.pop("fewer_trees")
    report["projection"] = vars(projection) if projection else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rerankers", nargs="+", choices=list(RERANKERS), default=["timing"])
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--measurement-first-plane-um", type=float)
    parser.add_argument("--event-origin-um", type=float)
    parser.add_argument("--blend-xy", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hold-out", type=int)
    group.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("Choose a positive CPU thread count")
    projection = None
    if args.measurement_first_plane_um is not None or args.event_origin_um is not None or args.blend_xy:
        if args.measurement_first_plane_um is None or args.event_origin_um is None:
            parser.error("Specify both the first measurement plane and the event origin")
        projection = EventProjection(args.measurement_first_plane_um, args.event_origin_um, args.blend_xy)
    names = model_names(args.rerankers, projection)
    scenes = image_scenes(args.project, projection)
    project_hash = sha256(args.project)
    summary = args.output / "summary.json"
    if summary.exists():
        parser.error("A summary already exists. Choose a fresh output directory.")
    if not args.summarize_only:
        for held in scenes if args.hold_out is None else [args.hold_out]:
            run_fold(
                scenes,
                held,
                args.output,
                project_hash,
                names,
                projection,
                args.device,
                args.cpu_threads,
                args.resume,
            )
    if args.hold_out is None:
        results = pool(scenes, args.output, project_hash, names, projection)
        write_json(results, summary)
        for name, result in results["models"].items():
            print(name, "projected AP", result["event_ap"], "strict 3D AP", result["strict_3d"]["event_ap"])


if __name__ == "__main__":
    main()
