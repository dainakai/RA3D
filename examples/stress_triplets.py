"""Replay saved motion-verifier folds under post-link measurement perturbations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ra3d._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ra3d.config import GEOMETRY_COLUMNS
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.measurement_noise import CASES, NOISE, STRESS_SEED, TRAIN_SEED, perturb_measurements
from ra3d.rerank import development_metrics
from ra3d.tracks import read_tracks
from ra3d.triplet_fusion import restore_triplet_order
from ra3d.triplet_model import TripletDetector, _training_files
from ra3d.triplet_motion import MOTION_LABEL


def selected_counts(rows, truth, threshold):
    """Count one-to-one matches at a prespecified score, independently for each criterion."""
    selected = np.flatnonzero(rows.score.to_numpy() >= threshold)
    projected = candidate_truth_adjacency(rows.assign(z_um=0.0), truth.assign(z_um=0.0))
    strict = candidate_truth_adjacency(rows, truth, **MOTION_LABEL)
    return dict(
        reviews=len(selected),
        projected=len(incremental_maximum_matching(selected, projected)[0]),
        strict=len(incremental_maximum_matching(selected, strict)[0]),
    )


def stress(
    *,
    project,
    model,
    output,
    cpu_threads=4,
    seed=STRESS_SEED,
    threshold=0.5,
    refine_position=False,
    blend_velocity=False,
    downrank_duplicates=False,
    review_budgets=(),
    rescorer=None,
    onset_model=None,
    tree_device="cpu",
):
    if seed < 0 or seed == TRAIN_SEED:
        raise ValueError("Choose a nonnegative evaluation seed different from the augmentation seed")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Use a score threshold between zero and one")
    if cpu_threads < 1:
        raise ValueError("Use a positive CPU thread count")
    review_budgets = tuple(review_budgets)
    if any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0
        for n in review_budgets
    ):
        raise ValueError("Review budgets must be nonnegative integers")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    fitted = TripletDetector(model, rescorer=rescorer, onset_model=onset_model)
    if blend_velocity and (fitted.offsets is None or refine_position):
        raise ValueError("Use --blend-velocity with v4–v6 and omit --refine-position")
    if downrank_duplicates and fitted.offsets is None:
        raise ValueError("--downrank-duplicates requires learned contact offsets")
    manifest = fitted.config
    if (
        fitted.verifier is None
        or not manifest["development"]
        or manifest["project_sha256"] != sha256(project)
    ):
        raise ValueError("Use the original project and a validated motion model with --save-fold-models")
    calibration = DepthCalibration(**manifest["training_calibration"])
    training = _training_files(project, calibration)
    if list(training) != manifest["training_scenes"]:
        raise ValueError("Training scene IDs have changed")
    tables = {case: {} for case in CASES}
    truth = {}
    records = {}
    for scene, (paths, units) in training.items():
        info = manifest["scenes"][str(scene)]
        if info["sha256"] != {key: sha256(path) for key, path in paths.items()} or info["units"] != vars(
            units
        ):
            raise ValueError(f"Changed training data in recording {scene}")
        detector = TripletDetector.from_fold(model, scene, manifest)
        saved = model / "folds" / f"scene{scene}.parquet"
        if sha256(saved) != info["fold"]["predictions_sha256"]:
            raise ValueError(f"Saved validation results have changed for recording {scene}")
        raw = read_tracks(paths["raw"])
        truth[scene] = read_table(paths["truth"])
        records[scene] = {}
        if rescorer is not None or onset_model is not None:
            # Verify the archived clean prediction before attaching either
            # classifier. Each supplement must omit this entire recording.
            original, _ = detector.predict(
                raw,
                scene_id=scene,
                calibration=calibration,
                units=units,
                cpu_threads=cpu_threads,
                tree_device=tree_device,
            )
            pd.testing.assert_frame_equal(original, read_table(saved), check_exact=True)
            subdir = Path("folds") / f"scene{scene}"
            detector = TripletDetector.from_fold(
                model,
                scene,
                manifest,
                rescorer=Path(rescorer) / subdir if rescorer is not None else None,
                onset_model=Path(onset_model) / subdir if onset_model is not None else None,
            )
        for case in CASES:
            tracks = perturb_measurements(raw, scene, case, seed=seed)
            rows, audit = detector.predict(
                tracks,
                scene_id=scene,
                calibration=calibration,
                units=units,
                cpu_threads=cpu_threads,
                tree_device=tree_device,
                refine_position=refine_position,
                blend_velocity=blend_velocity,
                downrank_duplicates=downrank_duplicates,
            )
            if case == "clean" and rescorer is None and onset_model is None:
                expected = read_table(saved)
                original = restore_triplet_order(rows) if downrank_duplicates else rows
                if refine_position:
                    original = rows[expected.columns].copy()
                    for key in GEOMETRY_COLUMNS:
                        original[key] = rows["child_" + key]
                elif blend_velocity:
                    # The observed child, event frame, depth, scores and order must still replay exactly.
                    changed = ["x_um", "y_um", "offset_xy_weight"]
                    original = original.drop(columns=changed)
                    expected = expected.drop(columns=changed)
                pd.testing.assert_frame_equal(original, expected, check_exact=True)
            tables[case][scene] = rows
            path = write_table(rows, output / case / f"scene{scene}.parquet")
            records[scene][case] = dict(
                sha256=sha256(path),
                observations=len(tracks),
                tracks=tracks.track_id.nunique(),
                candidates=audit["triplets"],
                selected=selected_counts(rows, truth[scene], threshold),
            )
            if blend_velocity:
                records[scene][case]["velocity_blend"] = audit["learned_offsets"]["velocity_blend"]
            if downrank_duplicates:
                records[scene][case]["duplicate_ranking"] = audit["duplicate_ranking"]
            if rescorer is not None:
                records[scene][case]["rescorer"] = audit["rescorer"]
            if onset_model is not None:
                records[scene][case]["onset"] = audit["onset"]
            if rescorer is not None or onset_model is not None:
                records[scene][case]["unique_children"] = audit["unique_children"]
            print(scene, case, len(rows), "proposals", flush=True)
    summaries = {}
    for case, predictions in tables.items():
        metrics = development_metrics(predictions, truth, strict=True, review_budgets=review_budgets)
        selected = {
            key: sum(row[case]["selected"][key] for row in records.values())
            for key in ("reviews", "projected", "strict")
        }
        summaries[case] = dict(metrics=metrics, selected=selected)
        print(
            case,
            "projected AP",
            metrics["event_ap"],
            "strict AP",
            metrics["strict_3d"]["event_ap"],
            flush=True,
        )
    report = dict(
        model_schema=manifest["schema"],
        manifest=fitted.model_sha256,
        tree_device=tree_device,
        **({"rescorer": fitted.rescorer.manifest} if rescorer is not None else {}),
        **({"onset": fitted.onset.manifest} if onset_model is not None else {}),
        evaluation_seed=seed,
        refine_position=refine_position,
        **({"blend_velocity": True} if blend_velocity else {}),
        **({"downrank_duplicates": True} if downrank_duplicates else {}),
        threshold=threshold,
        perturbations=NOISE,
        summaries=summaries,
        scenes=records,
    )
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--tree-device", default="cpu", help="Use cpu, native or cuda:N")
    parser.add_argument(
        "--onset-model",
        type=Path,
        help="Directory from train-triplet-onset --save-fold-models for this exact v6 fit",
    )
    parser.add_argument(
        "--rescorer",
        type=Path,
        help="Directory from train-triplet-rescorer --save-fold-models for this exact v6 fit",
    )
    parser.add_argument("--seed", type=int, default=STRESS_SEED)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--review-budget",
        dest="review_budgets",
        type=int,
        nargs="+",
        default=(),
        help="Report matches within each pooled review budget, keeping equal scores together",
    )
    parser.add_argument(
        "--downrank-duplicates", action="store_true", help="Lower the rank of nearby repeat contacts"
    )
    position = parser.add_mutually_exclusive_group()
    position.add_argument(
        "--refine-position", action="store_true", help="Refine the retained child positions in every case"
    )
    position.add_argument(
        "--blend-velocity", action="store_true", help="Use measured velocity for XY corrections in v4–v6"
    )
    stress(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
