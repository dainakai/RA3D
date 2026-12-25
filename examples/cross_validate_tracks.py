"""Refit every stage of a trajectory detector before scoring each omitted development scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from ra3d.acquisition import Acquisition
from ra3d.config import Units
from ra3d.evaluation import event_curve, operating_point
from ra3d.io import read_table, sha256, write_json
from ra3d.track_model import train_track_model, infer_tracks
from ra3d.workflow import load_project, prepare_training


RECIPES = {
    "standard": {},
    "extended": {"extended_motion": True},
    "fast": {"extended_motion": True, "fast_screen": True},
    "refined": {"refine_coordinates": True},
    "refined-fast": {"refine_coordinates": True, "fast_screen": True},
    "context": {"event_context": True},
    "context-fast": {"event_context": True, "fast_screen": True},
    "timing": {"contact_timing": True},
    "timing-fast": {"contact_timing": True, "fast_screen": True},
}


def development_scenes(project, recipes):
    """Ignore the final validation set. Inner preparation requires three training scenes."""
    scenes = load_project(project, trajectory_only=True)
    training = {s: scenes[s] for s in sorted(scenes) if scenes[s]["split"] == "train"}
    if len(training) < 4:
        raise ValueError("At least four independent training scenes are needed for outer validation")
    if not recipes or len(recipes) != len(set(recipes)) or not set(recipes) <= set(RECIPES):
        raise ValueError("Choose distinct trajectory recipes")
    owners = {}
    for s, spec in training.items():
        if any(name != "standard" for name in recipes) and not spec.get("candidate_tracks"):
            raise ValueError(f"Missing raw candidate_tracks in training scene {s}")
        for key in ("tracks", "candidate_tracks", "truth"):
            if spec.get(key):
                path = spec[key].resolve()
                if owners.setdefault(path, s) != s:
                    raise ValueError(f"Scenes {owners[path]} and {s} share a track or event file")
    return training


def first_at_90(curve):
    eligible = curve[curve.recall.ge(0.90)]
    return None if eligible.empty else eligible.iloc[0].to_dict()


def run_fold(scenes, held, recipes, output, project_hash, cpu_threads, *, fewer_trees=False):
    """Build a fresh inner project with no paths belonging to the omitted scene."""
    if held not in scenes:
        raise ValueError("Only training scenes can serve as outer folds")
    folder = output / f"hold-{held}"
    folder.mkdir(parents=True, exist_ok=False)
    inner = [s for s in scenes if s != held]
    spec = scenes[held]
    start = perf_counter()

    def log(stage):
        print(f"hold {held}  {stage}  {perf_counter() - start:.1f} s", flush=True)

    inner_project = folder / "training.json"
    write_json({"schema_version": 1, "scenes": [scenes[s] for s in inner]}, inner_project)
    log("preparing")
    prepared = folder / "prepared"
    plan = prepare_training(
        inner_project, prepared, trajectory_only=True, cpu_threads=cpu_threads, fewer_trees=fewer_trees
    )
    if set(plan["training_scenes"]) != set(inner) or plan["validation_scenes"]:
        raise ValueError("Unexpected scene membership in the inner project")
    result = {
        "held_out": held,
        "fewer_trees": fewer_trees,
        "training_scenes": inner,
        "project_sha256": project_hash,
        "models": {},
    }
    units = (
        Acquisition.load(spec["acquisition"]).units
        if spec.get("acquisition")
        else Units(**spec.get("units", {}))
    )
    for name in recipes:
        log("fitting " + name)
        root = folder / name
        model = train_track_model(
            prepared, root / "model", prepared=True, validate=True, cpu_threads=cpu_threads, **RECIPES[name]
        )
        if set(model["training_scenes"]) != set(inner):
            raise ValueError("Outer scene membership changed during fitting")
        point = model["development_conditional_on_prepared_static_scores"]["trajectory"]["first_at_90"]
        threshold = None if point is None else point["threshold"]
        log("predicting " + name)
        run = infer_tracks(
            spec["tracks"],
            root / "model",
            root / "run",
            candidate_tracks=spec.get("candidate_tracks"),
            units=units,
            scene_id=held,
            cpu_threads=cpu_threads,
        )
        result["models"][name] = {
            "inner_threshold": threshold,
            "model_sha256": run["model_sha256"],
            "predictions_sha256": sha256(root / "run/predictions.parquet"),
            "predicted_events": run["rows"],
        }
    # The held-out identity map is never used. Read the event truth for scoring only.
    result["truth_sha256"] = sha256(spec["truth"])
    write_json(result, folder / "fold.json")
    log("finished")


def summarize(scenes, recipes, output, project_hash, *, fewer_trees=False):
    """Combine completed folds using within-scene matching and fold-specific cutoffs."""
    truths = {}
    folds = {}
    for held, spec in scenes.items():
        rec = json.loads((output / f"hold-{held}" / "fold.json").read_text())
        if (
            rec["held_out"] != held
            or rec.get("fewer_trees", False) is not fewer_trees
            or set(rec["training_scenes"]) != set(scenes) - {held}
            or rec["project_sha256"] != project_hash
            or rec["truth_sha256"] != sha256(spec["truth"])
            or set(rec["models"]) != set(recipes)
        ):
            raise ValueError(f"Fold {held} has different inputs or training scenes")
        folds[held] = rec
        truths[held] = read_table(spec["truth"])
    report = {
        "project_sha256": project_hash,
        "fewer_trees": fewer_trees,
        "scenes": list(scenes),
        "models": {},
    }
    for name in recipes:
        predictions = {}
        per_scene = {}
        for held, fold in folds.items():
            row = fold["models"][name]
            path = output / f"hold-{held}" / name / "run/predictions.parquet"
            if sha256(path) != row["predictions_sha256"]:
                raise ValueError(f"Modified predictions for {held}, {name}")
            table = predictions[held] = read_table(path)
            curve, metrics = event_curve({held: table}, {held: truths[held]})
            per_scene[held] = {
                **row,
                "event_ap": metrics["event_ap"],
                "maximum_recall": metrics["maximum_recall"],
                "locked": operating_point(curve, row["inner_threshold"]),
            }
        curve, stats = event_curve(predictions, truths)
        stats.update(per_scene=per_scene, max_f1=float(curve.f1.max()), first_at_90=first_at_90(curve))
        points = [row["locked"] for row in per_scene.values()]
        stats["locked"] = None
        if all(p is not None for p in points):
            total = {
                k: sum(p[k] for p in points) for k in ["matched_events", "predicted_events", "truth_events"]
            }
            n = total["predicted_events"]
            matched = total["matched_events"]
            total.update(
                precision=matched / n if n else None,
                recall=matched / total["truth_events"],
                f1=2 * matched / (n + total["truth_events"]),
            )
            stats["locked"] = total
        _, strict = event_curve(
            predictions,
            truths,
            projected_xy=False,
            frame_tolerance=2,
            xy_tolerance_um=100,
            z_tolerance_um=500,
        )
        stats["strict_3d"] = strict
        report["models"][name] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=list(RECIPES), default=["fast", "refined-fast"])
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--fewer-trees",
        action="store_true",
        help="Use 128 boosting iterations for both screening classifiers in all folds",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hold-out", type=int, help="Run just this outer fold")
    group.add_argument("--summarize-only", action="store_true", help="Pool completed folds without fitting")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("Choose a positive thread count")
    project_hash = sha256(args.project)
    scenes = development_scenes(args.project, args.models)
    path = args.output / "summary.json"
    if path.exists():
        parser.error("A summary already exists. Choose a fresh output directory.")
    if not args.summarize_only:
        for held in scenes if args.hold_out is None else [args.hold_out]:
            run_fold(
                scenes,
                held,
                args.models,
                args.output,
                project_hash,
                args.cpu_threads,
                fewer_trees=args.fewer_trees,
            )
    if args.hold_out is None:
        results = summarize(scenes, args.models, args.output, project_hash, fewer_trees=args.fewer_trees)
        write_json(results, path)
        for name, m in results["models"].items():
            print(name, "AP", m["event_ap"], "maximum F1", m["max_f1"], "locked", m["locked"])


if __name__ == "__main__":
    main()
