"""Audit fixed-cutoff collision recall in bins of the smaller true parent diameter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ra3d._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ra3d.io import (
    read_table,
    require_columns,
    require_integer,
    require_unique,
    sha256,
    write_json,
    write_table,
)

EDGES = (50, 75, 100, 125, 150, 200)
DIAMETERS = ["parent1_diameter_um", "parent2_diameter_um"]
CRITERIA = {
    "projected": dict(frame_tolerance=5, xy_tolerance_um=350.0, z_tolerance_um=None),
    "strict": dict(frame_tolerance=2, xy_tolerance_um=100.0, z_tolerance_um=500.0),
}


def match_scene(scene, predictions, truth, threshold, *, include_sizes=True):
    """Match all sizes together. Each row of the result represents one annotated event."""
    if not np.isfinite(threshold):
        raise ValueError("Supply a finite score threshold for each scene")
    pred = predictions.reset_index(drop=True)
    truth = truth.reset_index(drop=True)
    for table, frame, fields, name in (
        (pred, "candidate_frame", ["score"], "predictions"),
        (truth, "frame", DIAMETERS if include_sizes else [], "truth"),
    ):
        for key in ("synth_seed", "scene_id"):
            if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
                raise ValueError(f"Unexpected {key} in {name} for scene {scene}")
        require_integer(table, [frame], name=name)
        require_columns(table, ["x_um", "y_um", "z_um", *fields], name=name, finite=True)
    require_unique(truth, ["collision_event_id"], name="truth")
    if truth.collision_event_id.isna().any() or (
        include_sizes and (truth[DIAMETERS].to_numpy(float) <= 0).any()
    ):
        raise ValueError("Each truth event needs an ID and both supplied parent diameters must be positive")
    scores = pred.score.to_numpy(float)
    order = np.argsort(-scores, kind="stable")
    selected = order[scores[order] >= threshold]
    result = truth[["collision_event_id"]].assign(scene_id=scene)
    if include_sizes:
        result["smaller_parent_um"] = truth[DIAMETERS].to_numpy(float).min(axis=1)
    for name, criteria in CRITERIA.items():
        if criteria["z_tolerance_um"] is None:
            graph = candidate_truth_adjacency(
                pred.assign(z_um=0.0), truth.assign(z_um=0.0), **(criteria | {"z_tolerance_um": 0.0})
            )
        else:
            graph = candidate_truth_adjacency(pred, truth, **criteria)
        for label, indices in (("selected", selected), ("all", order)):
            _, matched = incremental_maximum_matching(indices, graph)
            result[f"{name}_{label}"] = result.index.isin(matched)
    return result, dict(threshold=threshold, selected=len(selected), all=len(order), truth=len(truth))


def _counts(rows):
    values = {"truth": len(rows)}
    for name in CRITERIA:
        for which in ("selected", "all"):
            key = f"{name}_{which}"
            count = int(rows[key].sum())
            values[key] = dict(matches=count, recall=count / len(rows) if len(rows) else None)
    return values


def summarize(rows, scenes, edges=EDGES):
    """Unmatched reviews have no true parent size, so report their counts only globally."""
    if rows.empty:
        raise ValueError("At least one annotated event is required")
    edges = np.asarray(edges, float)
    if (
        edges.ndim != 1
        or not np.isfinite(edges).all()
        or not len(edges)
        or np.any(edges <= 0)
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Use strictly increasing, finite positive diameter edges in micrometres")
    overall = _counts(rows)
    for which in ("selected", "all"):
        total = sum(scene[which] for scene in scenes.values())
        for name in CRITERIA:
            cell = overall[f"{name}_{which}"]
            cell.update(reviews=total, unmatched=total - cell["matches"])
    if "smaller_parent_um" not in rows:
        return dict(criteria=CRITERIA, scenes=scenes, overall=overall, bins=None)
    indices = np.searchsorted(edges, rows.smaller_parent_um, side="right")
    bins = [
        dict(lower_um=low, upper_um=high, **_counts(rows.loc[indices == i]))
        for i, (low, high) in enumerate(zip([0, *edges], [*edges, None], strict=True))
    ]
    return dict(criteria=CRITERIA, scenes=scenes, overall=overall, bins=bins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        action="append",
        nargs=4,
        metavar=("ID", "PREDICTIONS", "TRUTH", "THRESHOLD"),
        required=True,
    )
    parser.add_argument("--edges", type=float, nargs="+", default=EDGES, help="Internal bin edges in µm")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    tables, scenes = [], {}
    for key, predictions, truth, threshold in args.scene:
        scene = int(key)
        if scene in scenes:
            parser.error(f"Duplicate scene {scene}")
        table, counts = match_scene(scene, read_table(predictions), read_table(truth), float(threshold))
        tables.append(table)
        scenes[scene] = dict(**counts, predictions_sha256=sha256(predictions), truth_sha256=sha256(truth))
    rows = pd.concat(tables, ignore_index=True)
    report = summarize(rows, scenes, args.edges)
    args.output.mkdir(exist_ok=False, parents=True)
    write_table(rows, args.output / "events.parquet")
    write_json(report, args.output / "summary.json")
    print(report["overall"])


if __name__ == "__main__":
    main()
