"""Replay saved motion-verifier folds under post-link measurement perturbations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_triplet_inputs import _load_model

from ra3d._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ra3d.config import GEOMETRY_COLUMNS
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.measurement_noise import CASES, NOISE, STRESS_SEED, TRAIN_SEED, perturb_measurements
from ra3d.rerank import development_metrics
from ra3d.tracks import read_tracks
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


def stress(*, project, model, output, cpu_threads=4, seed=STRESS_SEED, threshold=0.5, refine_position=False):
    if seed < 0 or seed == TRAIN_SEED:
        raise ValueError("Choose a nonnegative evaluation seed different from the augmentation seed")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Use a score threshold between zero and one")
    if cpu_threads < 1:
        raise ValueError("Use a positive CPU thread count")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    fitted = TripletDetector(model)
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
        detector = _load_model(model, scene, manifest, scenes=list(training))
        saved = model / "folds" / f"scene{scene}.parquet"
        if sha256(saved) != info["fold"]["predictions_sha256"]:
            raise ValueError(f"Saved validation results have changed for recording {scene}")
        raw = read_tracks(paths["raw"])
        truth[scene] = read_table(paths["truth"])
        records[scene] = {}
        for case in CASES:
            tracks = perturb_measurements(raw, scene, case, seed=seed)
            rows, audit = detector.predict(
                tracks,
                scene_id=scene,
                calibration=calibration,
                units=units,
                cpu_threads=cpu_threads,
                refine_position=refine_position,
            )
            if case == "clean":
                expected = read_table(saved)
                original = rows
                if refine_position:
                    original = rows[expected.columns].copy()
                    for key in GEOMETRY_COLUMNS:
                        original[key] = rows["child_" + key]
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
            print(scene, case, len(rows), "proposals", flush=True)
    summaries = {}
    for case, predictions in tables.items():
        metrics = development_metrics(predictions, truth, strict=True)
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
        evaluation_seed=seed,
        refine_position=refine_position,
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
    parser.add_argument("--seed", type=int, default=STRESS_SEED)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--refine-position", action="store_true", help="Refine the retained child positions in every case"
    )
    stress(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
