"""Compare triplets with calibrated trajectory or image predictions on omitted recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from recall_by_size import DIAMETERS, match_scene, summarize

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.io import json_value, read_table, sha256, write_json, write_table
from ra3d.rerank import development_metrics
from ra3d.tracks import read_tracks
from ra3d.triplet_fusion import _downrank_duplicates, check_base_weight, combine_triplets
from ra3d.triplet_model import TripletDetector, _training_files
from ra3d.workflow import load_project


def _check_triplet_project(project, manifest, calibration):
    """Allow a raw-only project only when its recordings match the validated detector."""
    if sha256(project) != manifest["project_sha256"]:
        raise ValueError("Use the exact project that fitted the triplet model")
    training = _training_files(project, calibration)
    if list(training) != manifest["training_scenes"]:
        raise ValueError("Different training recordings in triplet project")
    for scene, (paths, units) in training.items():
        info = manifest["scenes"][str(scene)]
        if info["units"] != vars(units) or info["sha256"] != {k: sha256(v) for k, v in paths.items()}:
            raise ValueError(f"Changed triplet observations, annotations or units for scene {scene}")


def _image_baseline(project, directory, summary, calibration):
    """Check the image comparison against its source inputs, models and omitted predictions."""
    from cross_validate_images import image_scenes, model_names, pool

    settings = summary.get("projection")
    names = list(summary.get("models", {}))
    if not isinstance(settings, dict) or "projected" not in names:
        raise ValueError("Use a completed image comparison with projected contact locations")
    projection = EventProjection(**settings)
    if any(settings.get(k) != v for k, v in vars(calibration).items()):
        raise ValueError("Triplets and image folds must use the same depth calibration")
    if names != model_names([k for k in names if k not in ("image", "projected")], projection):
        raise ValueError("Unexpected image comparison methods")
    scenes = image_scenes(project, projection)
    checked = pool(scenes, directory, sha256(project), names, projection)
    if json_value(checked) != summary:
        raise ValueError("Image summary differs from the saved models or predictions")
    metrics = summary["models"]["projected"]
    folds, points = {}, {}
    for scene in scenes:
        key = str(scene)
        folder = directory / f"hold-{scene}"
        other = [k for k in scenes if k != scene]
        for record in ("image/model/training_audit.json", "timing/model/reranker.json", "inner/folds.json"):
            if json.loads((folder / record).read_text())["training_scenes"] != other:
                raise ValueError(f"Image model did not omit recording {scene}")
        fold = json.loads((folder / "fold.json").read_text())
        row = metrics["per_scene"][key]
        folds[key] = dict(
            projected=row["predictions_sha256"],
            raw=fold["inputs"][key]["candidate_tracks"],
            truth=fold["truth_sha256"],
        )
        threshold = row["inner_threshold"]
        points[key] = None if threshold is None else dict(threshold=threshold)
    return folds, metrics, points


def _training_ranks(base, scenes):
    """Require a per-fold reference built from the other training recordings."""
    if "blend_training_ranks" not in base["metrics"]:
        raise ValueError("Run compare_projection.py with --compare-rank-reference first")
    for scene in scenes:
        fold = base["folds"][str(scene)]
        ref = fold.get("rank_reference", {})
        if (
            not fold.get("training_ranks")
            or not ref.get("model_sha256")
            or ref["model_sha256"] != fold.get("model_sha256")
            or set(ref.get("rows_by_scene", {})) != {str(s) for s in scenes if s != scene}
        ):
            raise ValueError(f"Missing or incompatible training ranks for scene {scene}")
    return base["metrics"]["blend_training_ranks"]


def _fold_predictions(
    root,
    scene,
    manifest,
    raw,
    original,
    calibration,
    units,
    cpu_threads,
    *,
    blend_velocity,
    rescorer=None,
    onset_model=None,
    tree_device="cpu",
):
    """Verify the archived selection, then replay the requested scene-excluded models."""
    from compare_triplet_inputs import _check_replay

    detector = TripletDetector.from_fold(root, scene, manifest)
    tracks = read_tracks(raw)
    options = dict(
        scene_id=scene, calibration=calibration, units=units, cpu_threads=cpu_threads, tree_device=tree_device
    )
    if rescorer is not None or onset_model is not None:
        baseline, _ = detector.predict(tracks, **options)
        pd.testing.assert_frame_equal(baseline, original, check_exact=True)
        subdir = Path("folds") / f"scene{scene}"
        detector = TripletDetector.from_fold(
            root,
            scene,
            manifest,
            rescorer=Path(rescorer) / subdir if rescorer is not None else None,
            onset_model=Path(onset_model) / subdir if onset_model is not None else None,
        )
    corrected, audit = detector.predict(tracks, blend_velocity=blend_velocity, **options)
    if rescorer is None:
        # The rescorer alone may change selection. Onset can shift time and XY.
        try:
            _check_replay(corrected, original, blend_velocity)
        except AssertionError as exc:
            raise ValueError(
                f"Correction changed the saved triplet selection or scores in scene {scene}"
            ) from exc
    details = {"fold_model_sha256": manifest["scenes"][str(scene)]["fold"]["model_sha256"]}
    if blend_velocity:
        details["velocity_blend"] = audit["learned_offsets"]["velocity_blend"]
    for key in ("rescorer", "onset"):
        if key in audit:
            details[key] = audit[key]
    return corrected, details


def compare(
    project,
    triplets,
    projection,
    output,
    triplet_project=None,
    *,
    image_folds=None,
    training_ranks=False,
    base_weight=1.0,
    keep_alternatives=False,
    blend_velocity=False,
    rescorer=None,
    onset_model=None,
    compare_duplicates=False,
    tree_device="cpu",
    cpu_threads=4,
    review_budgets=(),
):
    check_base_weight(base_weight)
    if cpu_threads < 1:
        raise ValueError("Use a positive number of CPU threads")
    review_budgets = tuple(review_budgets)
    if any(n < 0 for n in review_budgets):
        raise ValueError("Review budgets must be nonnegative")
    if (projection is None) == (image_folds is None):
        raise ValueError("Choose either calibrated trajectory or image folds")
    if training_ranks and projection is None:
        raise ValueError("--training-ranks requires --projection")
    kind = "image" if image_folds is not None else "trajectory"
    specs = load_project(project, trajectory_only=True)
    scenes = [s for s in sorted(specs) if specs[s]["split"] == "train"]
    model = triplets / "triplets.json"
    manifest = json.loads(model.read_text())
    replay = blend_velocity or rescorer is not None or onset_model is not None
    if tree_device != "cpu" and not replay:
        raise ValueError("--tree-device requires a triplet replay option")
    if compare_duplicates and not manifest.get("offsets"):
        raise ValueError("--compare-duplicates requires triplets with learned offsets")
    if blend_velocity and (
        manifest["schema"] not in ("ra3d.triplets.v4", "ra3d.triplets.v5", "ra3d.triplets.v6")
        or any(not manifest["scenes"][str(s)].get("fold", {}).get("model_sha256") for s in scenes)
    ):
        raise ValueError("--blend-velocity requires v4–v6 trained with --save-fold-models")
    source = (image_folds if image_folds is not None else projection) / "summary.json"
    base = json.loads(source.read_text())
    project_hash = sha256(project)
    if (
        base["project_sha256"] != project_hash
        or (triplet_project is None and manifest["project_sha256"] != project_hash)
        or manifest["training_scenes"] != scenes
        or base["scenes"] != scenes
        or not manifest.get("development")
    ):
        raise ValueError("Use validated triplets and projected folds for the same training recordings")
    calibration = DepthCalibration(**manifest["training_calibration"])
    _check_triplet_project(triplet_project or project, manifest, calibration)
    supplements = {}
    if rescorer is not None or onset_model is not None:
        fitted = TripletDetector(triplets, rescorer=rescorer, onset_model=onset_model)
        if fitted.rescorer is not None:
            supplements["rescorer"] = fitted.rescorer.manifest
        if fitted.onset is not None:
            supplements["onset"] = fitted.onset.manifest
    if image_folds is not None:
        folds, baseline_metrics, points = _image_baseline(project, image_folds, base, calibration)
    else:
        folds = base["folds"]
        baseline_metrics = _training_ranks(base, scenes) if training_ranks else base["metrics"]["blend"]
        points = baseline_metrics["operating_points"]
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        project_sha256=project_hash,
        triplet_project_sha256=manifest["project_sha256"],
        **{kind + "_projection_sha256": sha256(source)},
        triplets_sha256=sha256(model),
        **({"training_ranks": True} if training_ranks else {}),
        **({"blend_velocity": True} if blend_velocity else {}),
        **({"tree_device": tree_device} if replay else {}),
        **({"compare_duplicates": True} if compare_duplicates else {}),
        **supplements,
        training_scenes=scenes,
        folds={},
        metrics={},
    )
    baseline, children, both, truth, saved, ranked = {}, {}, {}, {}, {}, {}
    for s in scenes:
        key = str(s)
        spec = specs[s]
        row = manifest["scenes"][key]
        projected = folds[key]
        units = Units(**row["units"])
        if image_folds is not None:
            path = image_folds / f"hold-{s}/projected/run/predictions.parquet"
        else:
            folder = projection / "training-ranks" if training_ranks else projection
            path = folder / f"scene{s}.parquet"
        expected_hash = projected["training_ranks" if training_ranks else "projected"]
        held = triplets / "folds" / f"scene{s}.parquet"
        if (
            row["fold"]["training_scenes"] != [v for v in scenes if v != s]
            or sha256(held) != row["fold"]["predictions_sha256"]
            or sha256(path) != expected_hash
            or not (sha256(spec["truth"]) == projected["truth"] == row["sha256"]["truth"])
            or not (sha256(spec["candidate_tracks"]) == projected["raw"] == row["sha256"]["raw"])
            or sha256(spec["mapping"]) != row["sha256"]["mapping"]
        ):
            raise ValueError(f"Changed fold, measurements or annotations for scene {s}")
        truth[s], baseline[s], children[s] = read_table(spec["truth"]), read_table(path), read_table(held)
        correction = {}
        if replay:
            saved[s] = children[s]
            children[s], correction = _fold_predictions(
                triplets,
                s,
                manifest,
                spec["candidate_tracks"],
                saved[s],
                calibration,
                units,
                cpu_threads,
                blend_velocity=blend_velocity,
                onset_model=onset_model,
                rescorer=rescorer,
                tree_device=tree_device,
            )
            adjusted = write_table(children[s], output / "triplets" / f"scene{s}.parquet")
            correction["corrected_triplets_sha256"] = sha256(adjusted)
        if compare_duplicates:
            # Only rank the standalone table. Fusion resolves competing hypotheses itself.
            ranked[s], correction["duplicate_ranking"] = _downrank_duplicates(children[s])
            adjusted = write_table(ranked[s], output / "ranked-triplets" / f"scene{s}.parquet")
            correction["ranked_triplets_sha256"] = sha256(adjusted)
        both[s], counts = combine_triplets(
            baseline[s],
            children[s],
            scene_id=s,
            calibration=calibration,
            units=units,
            base_weight=base_weight,
            keep_alternatives=keep_alternatives,
        )
        path = write_table(both[s], output / f"scene{s}.parquet")
        report["folds"][s] = dict(
            **counts,
            **correction,
            combined_sha256=sha256(path),
            input_sha256=row["sha256"],
            **{kind + "_sha256": expected_hash},
            triplets_sha256=sha256(held),
        )
        print(s, counts["localized"], "updated", counts["added"], "added", flush=True)
    methods = {kind: baseline}
    if replay:
        methods["unadjusted_triplets"] = saved
    methods["triplets"] = children
    if compare_duplicates:
        methods["ranked_triplets"] = ranked
    methods["combined"] = both
    expected_metrics = {
        kind: baseline_metrics,
        ("unadjusted_triplets" if replay else "triplets"): manifest["development"],
    }
    for name, tables in methods.items():
        metrics = development_metrics(tables, truth, strict=True, review_budgets=review_budgets)
        if name in expected_metrics:
            expected = expected_metrics[name]
            if any(
                metrics[k] != expected[k]
                for k in ("event_ap", "truth_events", "predicted_events", "strict_3d")
            ):
                raise ValueError(f"Input metrics changed for {name}")
        report["metrics"][name] = metrics
    # A sensitivity check at a shared pre-existing training cutoff, not a new optimum.
    if all(points[str(s)] is not None for s in scenes):
        rows, counts = [], {}
        sizes = all(set(DIAMETERS) <= set(table) for table in truth.values())
        for s in scenes:
            table, counts[s] = match_scene(
                s, both[s], truth[s], points[str(s)]["threshold"], include_sizes=sizes
            )
            rows.append(table)
        report[f"combined_at_{kind}_cutoffs"] = summarize(pd.concat(rows, ignore_index=True), counts)
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-ranks",
        action="store_true",
        help="Select the training-ranks tables saved by compare_projection.py --compare-rank-reference",
    )
    parser.add_argument(
        "--keep-alternatives",
        action="store_true",
        help="Keep both sets of contact locations and lower the priority of nearby duplicates",
    )
    parser.add_argument(
        "--blend-velocity",
        action="store_true",
        help="Use saved v4–v6 fold models to adjust XY and also report the unadjusted triplets",
    )
    parser.add_argument("--cpu-threads", type=int, default=4, help="Threads per saved triplet fold")
    parser.add_argument(
        "--tree-device", default="cpu", help="Tree device for triplet replay: cpu, native or cuda:N"
    )
    parser.add_argument("--onset-model", type=Path, help="Onset model with saved v6 folds")
    parser.add_argument("--rescorer", type=Path, help="Proposal rescorer with saved v6 folds")
    parser.add_argument(
        "--compare-duplicates",
        action="store_true",
        help="Also evaluate duplicate ranking on standalone triplets, keeping fusion unchanged",
    )
    parser.add_argument(
        "--base-weight", type=float, default=1.0, help="Use 0.5 to favor triplets in the ranking"
    )
    parser.add_argument(
        "--review-budget",
        type=int,
        nargs="+",
        default=(),
        dest="review_budgets",
        help="Count projected and strict one-to-one matches at each pooled review limit",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--projection", type=Path, help="Projected trajectory folds")
    inputs.add_argument(
        "--image-folds", type=Path, help="Projected timing folds from cross_validate_images.py"
    )
    for arg in ("project", "triplets", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--triplet-project",
        type=Path,
        help="Separate raw-only training YAML with the same recordings, labels and mappings",
    )
    report = compare(**vars(parser.parse_args()))
    for name, m in report["metrics"].items():
        print(name, m["event_ap"], m["strict_3d"]["event_ap"], m["first_at_90"])
        for gate, budgets in m.get("review_budgets", {}).items():
            for point in budgets:
                print(
                    name,
                    gate,
                    point["budget"],
                    "budget",
                    point["predicted_events"],
                    "reviews",
                    point["matched_events"],
                    "matches",
                )


if __name__ == "__main__":
    main()
