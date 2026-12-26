"""Audit collision recall by smaller parent diameter at fixed cutoffs or one pooled review budget."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ra3d._core.matching import incremental_maximum_matching
from ra3d.event_neighbors import event_neighbors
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


def pooled_cutoff(tables, budget):
    """Use predictions alone to keep the largest complete score prefix across all recordings."""
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Supply a nonnegative integer review budget")
    scores = []
    for table in tables:
        require_columns(table, ["score"], name="predictions", finite=True)
        scores.append(table.score.to_numpy(float))
    if not scores:
        raise ValueError("Supply at least one recording")
    levels, sizes = np.unique(np.concatenate(scores), return_counts=True)
    totals = sizes[::-1].cumsum()
    n = int(np.searchsorted(totals, budget, side="right"))
    reviews = int(totals[n - 1]) if n else 0
    return dict(
        budget=int(budget),
        predicted_events=reviews,
        unused=int(budget) - reviews,
        next_group_size=int(sizes[-n - 1]) if n < len(sizes) else 0,
        threshold=float(levels[-n]) if n else None,
    )


def match_prefixes(scene, predictions, truth, thresholds, *, include_sizes=False, include_all=False):
    """Map each truth row to a zero-based input row or -1 at each inclusive score cutoff.

    A threshold of None selects nothing. The graph is shared across selections,
    but a larger prefix can reassign an earlier proposal to another event.
    """
    if not thresholds or (include_all and "all" in thresholds):
        raise ValueError("Supply one or more named thresholds and reserve 'all' for the full ranking")
    if any(value is not None and not np.isfinite(value) for value in thresholds.values()):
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
    counts = {
        key: 0 if value is None else int(np.count_nonzero(scores >= value))
        for key, value in thresholds.items()
    }
    if include_all:
        counts["all"] = len(scores)
    order = np.argsort(-scores, kind="stable")[: max(counts.values())]
    ranked = pred[["candidate_frame", "x_um", "y_um", "z_um"]].iloc[order]
    matches = {key: {} for key in counts}
    for name, criteria in CRITERIA.items():
        if criteria["z_tolerance_um"] is None:
            graph = event_neighbors(
                ranked.assign(z_um=0.0), truth.assign(z_um=0.0), **(criteria | {"z_tolerance_um": 0.0})
            )
        else:
            graph = event_neighbors(ranked, truth, **criteria)
        eligible = np.sort(np.fromiter(graph, dtype=np.intp))
        by_count = {}
        for label, n in counts.items():
            if n not in by_count:
                _, matched = incremental_maximum_matching(eligible[: eligible.searchsorted(n)], graph)
                rows = np.full(len(truth), -1, dtype=np.intp)
                rows[list(matched)] = order[list(matched.values())]
                by_count[n] = rows
            matches[label][name] = by_count[n]
    return matches, counts


def match_scene(scene, predictions, truth, threshold, *, include_sizes=True):
    """Match all sizes together. Each row of the result represents one annotated event."""
    matches, counts = match_prefixes(
        scene, predictions, truth, {"selected": threshold}, include_sizes=include_sizes, include_all=True
    )
    result = truth[["collision_event_id"]].reset_index(drop=True).assign(scene_id=scene)
    if include_sizes:
        result["smaller_parent_um"] = truth[DIAMETERS].to_numpy(float).min(axis=1)
    for name in CRITERIA:
        for label in counts:
            result[f"{name}_{label}"] = matches[label][name] >= 0
    return result, dict(threshold=threshold, **counts, truth=len(truth))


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
        nargs="+",
        metavar="FIELD",
        help="ID PREDICTIONS TRUTH THRESHOLD per recording. Omit THRESHOLD with --review-budget.",
        required=True,
    )
    parser.add_argument(
        "--review-budget",
        type=int,
        help="Maximum reviews across all recordings, keeping tied scores together",
    )
    parser.add_argument("--edges", type=float, nargs="+", default=EDGES, help="Internal bin edges in µm")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    pooled = args.review_budget is not None
    if any(len(row) != (3 if pooled else 4) for row in args.scene):
        parser.error(
            "Use --scene ID PREDICTIONS TRUTH with --review-budget, or --scene ID PREDICTIONS TRUTH THRESHOLD"
        )
    point, inputs = None, {}
    if pooled:
        # Keep only the columns needed for matching, and use the same scores in both passes.
        fields = ["synth_seed", "scene_id", "candidate_frame", "score", "x_um", "y_um", "z_um"]
        for key, predictions, _ in args.scene:
            if int(key) in inputs:
                parser.error(f"Duplicate scene {key}")
            inputs[int(key)] = read_table(predictions).filter(items=fields).copy()
        point = pooled_cutoff(inputs.values(), args.review_budget)
    tables, scenes = [], {}
    for key, predictions, truth, *cutoff in args.scene:
        scene = int(key)
        if scene in scenes:
            parser.error(f"Duplicate scene {scene}")
        threshold = point["threshold"] if pooled else float(cutoff[0])
        pred = inputs.pop(scene) if pooled else read_table(predictions)
        table, counts = match_scene(scene, pred, read_table(truth), threshold)
        tables.append(table)
        scenes[scene] = dict(**counts, predictions_sha256=sha256(predictions), truth_sha256=sha256(truth))
    rows = pd.concat(tables, ignore_index=True)
    report = summarize(rows, scenes, args.edges)
    if pooled:
        if sum(counts["selected"] for counts in scenes.values()) != point["predicted_events"]:
            raise ValueError("Prediction counts changed during budget selection")
        report["review_budget"] = point
    args.output.mkdir(exist_ok=False, parents=True)
    write_table(rows, args.output / "events.parquet")
    write_json(report, args.output / "summary.json")
    print(report["overall"])


if __name__ == "__main__":
    main()
