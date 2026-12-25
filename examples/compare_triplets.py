"""Combine scene-excluded triplet predictions with calibrated trajectory folds and compare recall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from recall_by_size import match_scene, summarize

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.rerank import development_metrics
from ra3d.triplet_fusion import combine_triplets
from ra3d.workflow import load_project


def compare(project, triplets, projection, output):
    specs = load_project(project, trajectory_only=True)
    scenes = [s for s in sorted(specs) if specs[s]["split"] == "train"]
    model = triplets / "triplets.json"
    manifest = json.loads(model.read_text())
    source = projection / "summary.json"
    base = json.loads(source.read_text())
    project_hash = sha256(project)
    if (
        base["project_sha256"] != project_hash
        or manifest["project_sha256"] != project_hash
        or manifest["training_scenes"] != scenes
        or base["scenes"] != scenes
        or not manifest.get("development")
    ):
        raise ValueError("Use validated triplets and projected folds from the same training project")
    calibration = DepthCalibration(**manifest["training_calibration"])
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        project_sha256=project_hash,
        trajectory_projection_sha256=sha256(source),
        triplets_sha256=sha256(model),
        training_scenes=scenes,
        folds={},
        metrics={},
    )
    trajectory, children, both, truth = {}, {}, {}, {}
    for s in scenes:
        key = str(s)
        spec = specs[s]
        row = manifest["scenes"][key]
        projected = base["folds"][key]
        units = Units(**row["units"])
        path = projection / f"scene{s}.parquet"
        held = triplets / "folds" / f"scene{s}.parquet"
        if (
            row["fold"]["training_scenes"] != [v for v in scenes if v != s]
            or sha256(held) != row["fold"]["predictions_sha256"]
            or sha256(path) != projected["projected"]
            or not (sha256(spec["truth"]) == projected["truth"] == row["sha256"]["truth"])
            or not (sha256(spec["candidate_tracks"]) == projected["raw"] == row["sha256"]["raw"])
            or sha256(spec["mapping"]) != row["sha256"]["mapping"]
        ):
            raise ValueError(f"Changed fold, measurements or annotations for scene {s}")
        truth[s], trajectory[s], children[s] = read_table(spec["truth"]), read_table(path), read_table(held)
        both[s], counts = combine_triplets(
            trajectory[s], children[s], scene_id=s, calibration=calibration, units=units
        )
        path = write_table(both[s], output / f"scene{s}.parquet")
        report["folds"][s] = dict(
            **counts,
            combined_sha256=sha256(path),
            input_sha256=row["sha256"],
            trajectory_sha256=projected["projected"],
            triplets_sha256=sha256(held),
        )
        print(s, counts["localized"], "updated", counts["added"], "added", flush=True)
    for name, tables in (("trajectory", trajectory), ("triplets", children), ("combined", both)):
        metrics = development_metrics(tables, truth, strict=True)
        if name != "combined":
            expected = manifest["development"] if name == "triplets" else base["metrics"]["blend"]
            if any(
                metrics[k] != expected[k]
                for k in ("event_ap", "truth_events", "predicted_events", "strict_3d")
            ):
                raise ValueError(f"Input metrics changed for {name}")
        report["metrics"][name] = metrics
    # A sensitivity check at a shared pre-existing training cutoff, not a new optimum.
    points = base["metrics"]["blend"]["operating_points"]
    if all(points[str(s)] is not None for s in scenes):
        rows, counts = [], {}
        for s in scenes:
            table, counts[s] = match_scene(s, both[s], truth[s], points[str(s)]["threshold"])
            rows.append(table)
        report["combined_at_trajectory_cutoffs"] = summarize(pd.concat(rows, ignore_index=True), counts)
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "triplets", "projection", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    report = compare(**vars(parser.parse_args()))
    for name, m in report["metrics"].items():
        print(name, m["event_ap"], m["strict_3d"]["event_ap"], m["first_at_90"])


if __name__ == "__main__":
    main()
