"""Compare fitted, depth-projected and XY-blended locations in completed outer folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from audit_contact_timing import paired_errors, summarize
from cross_validate_tracks import development_scenes

from ra3d.config import Units
from ra3d.event_projection import EventProjection
from ra3d.evaluation import event_curve, operating_point
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.rank_reference import build_rank_reference
from ra3d.rerank import development_metrics
from ra3d.track_model import TrackDetector
from ra3d.tracks import read_tracks


def read_fold(folder, scene, spec, recipe, scenes, project_hash, point):
    """Verify that the source files and training cutoff belong to this omitted recording."""
    fold = folder / f"hold-{scene}"
    path = fold / recipe
    records = json.loads((fold / "fold.json").read_text())
    manifest = path / "model/trajectory.json"
    model = json.loads(manifest.read_text())
    run = json.loads((path / "run/run.json").read_text())
    predictions = path / "run/predictions.parquet"
    train = [s for s in scenes if s != scene]
    decision = model["development_conditional_on_prepared_static_scores"]["trajectory"]["first_at_90"]
    cutoff = None if decision is None else decision["threshold"]
    if (
        records["held_out"] != scene
        or records["project_sha256"] != project_hash
        or records["training_scenes"] != train
        or model["training_scenes"] != train
        or run["scene_id"] != scene
        or run["model_sha256"] != sha256(manifest)
        or run["model_sha256"] != point["model_sha256"]
        or sha256(predictions) != point["predictions_sha256"]
        or run["candidate_tracks_sha256"] != sha256(spec["candidate_tracks"])
        or records["truth_sha256"] != sha256(spec["truth"])
        or cutoff != point["inner_threshold"]
    ):
        raise ValueError(f"Different fold, inputs, model, predictions or cutoff for scene {scene}")
    return read_table(predictions), Units(**run["units"])


def performance(tables, truth, points):
    """Compute pooled AP and apply each model's original training-only cutoff unchanged."""
    stats = development_metrics(tables, truth, strict=True)
    locked = {}
    strict = {}
    for s, table in tables.items():
        predictions, labels = {s: table}, {s: truth[s]}
        curve, _ = event_curve(predictions, labels)
        locked[s] = operating_point(curve, points[str(s)]["inner_threshold"])
        _, metrics = event_curve(
            predictions,
            labels,
            projected_xy=False,
            frame_tolerance=2,
            xy_tolerance_um=100,
            z_tolerance_um=500,
        )
        strict[s] = metrics["event_ap"]
    stats.update(operating_points=locked, strict_per_scene=strict, locked=None)
    if all(point is not None for point in locked.values()):
        reviews = sum(row["predicted_events"] for row in locked.values())
        matches = sum(row["matched_events"] for row in locked.values())
        stats["locked"] = {
            "reviews": reviews,
            "matches": matches,
            "unmatched": reviews - matches,
            "precision": matches / reviews if reviews else None,
            "recall": matches / stats["truth_events"],
        }
    return stats


def compare(
    project, folds, recipe, projection, output, *, identity_audit=False, compare_rank_reference=False
):
    scenes = development_scenes(project, [recipe])
    summary = json.loads((folds / "summary.json").read_text())
    project_hash = sha256(project)
    if summary["project_sha256"] != project_hash or list(scenes) != summary["scenes"]:
        raise ValueError("Project or training scenes do not match the completed folds")
    if recipe not in summary["models"]:
        raise ValueError(f"No completed folds for {recipe}")
    points = summary["models"][recipe]["per_scene"]
    report = {
        "project_sha256": project_hash,
        "recipe": recipe,
        "fewer_trees": summary.get("fewer_trees", False),
        "scenes": list(scenes),
        "folds": {},
        "metrics": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    tables = {"base": {}, "depth": {}, "blend": {}}
    if compare_rank_reference:
        tables["blend_training_ranks"] = {}
    paired = []
    truth = {}
    for s, spec in scenes.items():
        table, units = read_fold(folds, s, spec, recipe, scenes, project_hash, points[str(s)])
        projected = projection.from_tracks(table, read_tracks(spec["candidate_tracks"]), units)
        target = write_table(projected, output / f"scene{s}.parquet")
        tables["base"][s] = table
        tables["depth"][s] = table.assign(z_um=projected.z_um)
        tables["blend"][s] = projected
        truth[s] = read_table(spec["truth"])
        entry = {
            "source": points[str(s)]["predictions_sha256"],
            "projected": sha256(target),
            "audit": projection.audit(projected),
            "truth": sha256(spec["truth"]),
            "raw": sha256(spec["candidate_tracks"]),
            "model_sha256": points[str(s)]["model_sha256"],
        }
        if compare_rank_reference:
            fold = folds / f"hold-{s}"
            original = json.loads((fold / recipe / "run/run.json").read_text())
            if (
                original["input_tracks_sha256"] != sha256(spec["tracks"])
                or "rank_reference" in original["audit"]
            ):
                raise ValueError(f"Expected the original smoothed input and recording ranks for scene {s}")
            ref = output / "references" / f"hold-{s}"
            model = fold / recipe / "model"
            build_rank_reference(model, fold / "prepared", ref)
            detector = TrackDetector(model, rank_reference=ref)
            revised, run = detector.predict(
                spec["tracks"],
                candidate_tracks=spec["candidate_tracks"],
                units=units,
                scene_id=s,
                projection=projection,
            )
            keys = ["candidate_id", "base_score", "_lineage_rank", "candidate_frame_raw"]
            source = table[keys].sort_values("candidate_id").reset_index(drop=True)
            current = revised[keys].sort_values("candidate_id").reset_index(drop=True)
            if detector.model_sha256 != entry["model_sha256"] or not current.equals(source):
                raise ValueError(f"Different model or raw proposals for scene {s}")
            tables["blend_training_ranks"][s] = revised
            saved = write_table(revised, output / "training-ranks" / f"scene{s}.parquet")
            entry.update(training_ranks=sha256(saved), rank_reference=run["audit"]["rank_reference"])
        if identity_audit:
            pairs = paired_errors(table, projected, truth[s], read_table(spec["mapping"]))
            paired.append(pairs.assign(scene=s))
            entry["paired"] = summarize(pairs, len(truth[s]))
            entry["mapping"] = sha256(spec["mapping"])
        report["folds"][s] = entry
        print(f"Compared {len(table)} proposals in scene {s}", flush=True)
    if paired:
        rows = pd.concat(paired, ignore_index=True)
        write_table(rows, output / "pairs.parquet")
        report["paired"] = summarize(rows, sum(map(len, truth.values())))
    for key, run in tables.items():
        stats = performance(run, truth, points)
        report["metrics"][key] = stats
        print(key, "projected AP", stats["event_ap"], "strict AP", stats["strict_3d"]["event_ap"])
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["project", "folds", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--recipe",
        choices=["refined", "refined-fast", "context", "context-fast", "timing", "timing-fast"],
        default="timing-fast",
    )
    parser.add_argument("--measurement-first-plane-um", type=float, required=True)
    parser.add_argument("--event-origin-um", type=float, required=True)
    parser.add_argument(
        "--compare-rank-reference",
        action="store_true",
        help="Also replay projected inference with a reference built solely from each fold's training scenes",
    )
    parser.add_argument(
        "--identity-audit",
        action="store_true",
        help="Use verified parent and child identities for a paired error audit",
    )
    args = parser.parse_args()
    projection = EventProjection(args.measurement_first_plane_um, args.event_origin_um, blend_xy=True)
    compare(
        args.project,
        args.folds,
        args.recipe,
        projection,
        args.output,
        identity_audit=args.identity_audit,
        compare_rank_reference=args.compare_rank_reference,
    )


if __name__ == "__main__":
    main()
