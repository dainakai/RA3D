"""Compare observed and estimated contact coordinates on the same identity-verified mergers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_triplet_identities import audit_scene, counts
from compare_triplet_inputs import _load_model

from ra3d.config import GEOMETRY_COLUMNS
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.tracks import read_tracks
from ra3d.triplet_model import TripletDetector, _training_files


def paired_errors(scene, observed, refined, learned, truth, mapping, threshold):
    """Fix the original one-to-one assignment before looking at either correction."""
    for events in (refined, learned):
        original = events[observed.columns].copy()
        if "child_frame" in events:
            original["candidate_frame"] = events.child_frame
        for key in GEOMETRY_COLUMNS:
            original[key] = events["child_" + key]
        if not original.equals(observed):
            raise ValueError(f"Changed scores, ordering or child observations in scene {scene}")
    assignments = audit_scene(scene, observed, truth, mapping, threshold)
    fixed = assignments.loc[assignments.projected_identity.eq("verified")]
    result = fixed[["scene_id", "candidate_id", "projected_event_id"]].reset_index(drop=True)
    target = truth.set_index("collision_event_id").loc[fixed.projected_event_id]
    for label, events in (("observed", observed), ("refined", refined), ("learned", learned)):
        rows = events.set_index("candidate_id").loc[fixed.candidate_id]
        dx, dy, dz = (rows[GEOMETRY_COLUMNS].to_numpy() - target[GEOMETRY_COLUMNS].to_numpy()).T
        result[label + "_xy_um"] = np.hypot(dx, dy)
        result[label + "_z_um"] = abs(dz)
        result[label + "_frames"] = rows.candidate_frame.to_numpy() - target.frame.to_numpy()
    return assignments, result


def compare(*, project, observed, learned, threshold, output, cpu_threads=4):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or cpu_threads < 1:
        raise ValueError("Use a threshold from 0 to 1 and a positive number of CPU threads")
    models = [observed, learned]
    configs = [TripletDetector(root).config for root in models]
    calibration = DepthCalibration(**configs[0]["training_calibration"])
    training = _training_files(project, calibration)
    for version, cfg in zip((3, 4), configs, strict=True):
        if (
            cfg["schema"] != f"ra3d.triplets.v{version}"
            or not cfg["development"]
            or cfg["training_calibration"] != vars(calibration)
            or cfg["training_scenes"] != list(training)
            or cfg["project_sha256"] != sha256(project)
        ):
            raise ValueError("Use v3 and v4 trained on the same project with saved folds")
    assignments, matches = [], []
    for scene, (paths, units) in training.items():
        predictions = []
        digests = {k: sha256(p) for k, p in paths.items()}
        for root, cfg in zip(models, configs, strict=True):
            spec = cfg["scenes"][str(scene)]
            saved = root / "folds" / f"scene{scene}.parquet"
            if (
                spec["sha256"] != digests
                or spec["units"] != vars(units)
                or sha256(saved) != spec["fold"]["predictions_sha256"]
            ):
                raise ValueError(f"Changed training data or validation predictions for scene {scene}")
            predictions.append(read_table(saved))
            detector = _load_model(root, scene, cfg, scenes=list(training))
            if root == observed:
                refined, _ = detector.predict(
                    read_tracks(paths["raw"]),
                    scene_id=scene,
                    units=units,
                    calibration=calibration,
                    cpu_threads=cpu_threads,
                    refine_position=True,
                )
        before, after = predictions
        original, fixed = paired_errors(
            scene, before, refined, after, read_table(paths["truth"]), read_table(paths["mapping"]), threshold
        )
        assignments.append(original)
        matches.append(fixed)
    rows = pd.concat(matches, ignore_index=True)
    if rows.empty:
        raise ValueError("No matches with three verified particle identities at this threshold")
    report = dict(
        threshold=threshold,
        training_scenes=list(training),
        model_sha256={f"v{v}": sha256(root / "triplets.json") for v, root in enumerate(models, 3)},
        observed_selection=counts(pd.concat(assignments, ignore_index=True)),
        fixed_matches=len(rows),
        errors={},
    )
    for stage in ("observed", "refined", "learned"):
        dt = rows[stage + "_frames"]
        report["errors"][stage] = dict(
            exact_frames=int(dt.eq(0).sum()),
            mean_abs_frames=float(abs(dt).mean()),
            mean_radial_xy_um=float(rows[stage + "_xy_um"].mean()),
            mean_abs_z_um=float(rows[stage + "_z_um"].mean()),
        )
    output.mkdir(parents=True, exist_ok=False)
    write_table(rows, output / "fixed.parquet")
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "observed", "learned", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True, help="Cutoff for the original v3 scores")
    parser.add_argument("--cpu-threads", type=int, default=4)
    print(compare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
