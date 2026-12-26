"""Compare saved predictions on one fully labeled recording at preselected cutoffs and equal budgets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from recall_by_size import CRITERIA, match_scene

from ra3d.evaluation import (
    event_curve,
    negative_control,
    operating_point,
    review_budget,
)
from ra3d.io import (
    read_table,
    require_integer,
    require_unique,
    sha256,
    write_json,
    write_table,
)


def _check_recording(rows, scene, first, frames, column, *, allow_corrected_times=False):
    require_integer(rows, [column])
    for name in ("scene_id", "synth_seed"):
        if name in rows and (rows[name].isna().any() or not rows[name].eq(scene).all()):
            raise ValueError(f"Unexpected {name} for scene {scene}")
    times = pd.to_numeric(rows[column])
    outside = ~times.between(first, first + frames - 1)
    audit = {}
    if outside.any():
        # The original paper cascade can estimate contact just before the first
        # frame. Check the observation time, keeping the estimate for matching.
        anchor = next((k for k in ("candidate_frame_raw", "identity_candidate_frame") if k in rows), None)
        if not allow_corrected_times or anchor is None:
            raise ValueError(f"{column} falls outside the recording")
        observed = rows.loc[outside, [anchor]]
        require_integer(observed, [anchor])
        if not pd.to_numeric(observed[anchor]).between(first, first + frames - 1).all():
            raise ValueError(f"{anchor} falls outside the recording")
        audit = dict(extrapolated_contacts=int(outside.sum()), observation_column=anchor)
    if column == "candidate_frame" and "candidate_id" in rows:
        require_unique(rows, ["candidate_id"], name="predictions")
        if rows.candidate_id.isna().any():
            raise ValueError("Missing candidate ID")
    return audit


def _evaluate(scene, proposals, truth, cutoff, budgets):
    metrics = {}
    for protocol, limits in CRITERIA.items():
        projected = limits["z_tolerance_um"] is None
        gate = dict(limits, projected_xy=projected)
        if projected:
            del gate["z_tolerance_um"]
        curve, stats = event_curve({scene: proposals}, {scene: truth}, **gate)
        fixed = operating_point(curve, cutoff)
        fixed["unmatched_reviews"] = fixed["predicted_events"] - fixed["matched_events"]
        metrics[protocol] = dict(
            event_ap=stats["event_ap"],
            maximum_recall=stats["maximum_recall"],
            fixed=fixed,
            budgets=[review_budget(curve, budget) for budget in budgets],
        )
    return metrics


def _paired_rows(scene, name, proposals, truth, metrics, frames, reference):
    points = []
    flags = []
    selections = {"fixed": {key: stats["fixed"] for key, stats in metrics.items()}}
    for i, point in enumerate(metrics["projected"]["budgets"]):
        selections[f"budget_{point['budget']}"] = {key: stats["budgets"][i] for key, stats in metrics.items()}
    for selection, methods in selections.items():
        threshold = methods["projected"]["threshold"]
        rows, counts = match_scene(scene, proposals, truth, threshold, include_sizes=False)
        rows = rows[["scene_id", "collision_event_id", "projected_selected", "strict_selected"]].assign(
            frame=truth.frame.to_numpy(), method=name, selection=selection
        )
        for protocol, point in methods.items():
            found = rows[f"{protocol}_selected"].to_numpy()
            if (
                point["threshold"] != threshold
                or counts["selected"] != point["predicted_events"]
                or int(found.sum()) != point["matched_events"]
            ):
                raise RuntimeError("Event assignments disagree with the complete score prefix")
            prior = reference.setdefault((selection, protocol), found)
            delta = found.astype(np.int8) - prior.astype(np.int8)
            rows[f"{protocol}_delta"] = delta
            points.append(
                dict(
                    method=name,
                    selection=selection,
                    protocol=protocol,
                    **point,
                    missed_events=len(truth) - int(found.sum()),
                    reviews_per_1000_frames=counts["selected"] * 1000 / frames,
                    gained=int((delta > 0).sum()),
                    lost=int((delta < 0).sum()),
                )
            )
        flags.append(rows)
    return points, flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("NAME", "PREDICTIONS", "CUTOFF"),
        required=True,
    )
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--scene-id", required=True, type=int)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument(
        "--frames",
        required=True,
        type=int,
        help="Full recording length, including empty frames",
    )
    parser.add_argument("--review-budget", type=int, nargs="+", default=[])
    parser.add_argument(
        "--negative-control",
        action="store_true",
        help="Require verified empty event truth",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.frames <= 0 or args.first_frame < -(2**63) or args.first_frame + args.frames > 2**63:
        parser.error("Supply a positive length and a valid recording interval")
    if args.negative_control and args.review_budget:
        parser.error("Use only fixed cutoffs on a negative control")
    if len(set(args.review_budget)) != len(args.review_budget) or any(k < 0 for k in args.review_budget):
        parser.error("Supply distinct nonnegative review budgets")
    truth = read_table(args.truth)
    if truth.empty != args.negative_control:
        parser.error(
            "Use --negative-control only with verified empty truth. Otherwise supply annotated mergers."
        )
    scene, first, frames = args.scene_id, args.first_frame, args.frames
    _check_recording(truth, scene, first, frames, "frame")
    methods, reference, points, events = {}, {}, [], []
    for name, path, value in args.run:
        if not name.strip() or name in methods:
            parser.error("Use a unique nonempty name for each run")
        cutoff = float(value)
        proposals = read_table(path)
        audit = _check_recording(
            proposals,
            scene,
            first,
            frames,
            "candidate_frame",
            allow_corrected_times=not args.negative_control,
        )
        record = dict(predictions_sha256=sha256(path), proposals=len(proposals), threshold=cutoff, **audit)
        if args.negative_control:
            result = negative_control(proposals, truth, frames=frames, first_frame=first, thresholds=[cutoff])
            point = result["operating_points"][0]
            record.update(negative=result, selected=point["unmatched_reviews"])
            points.append(dict(method=name, selection="fixed", protocol="negative_control", **point))
        else:
            metrics = _evaluate(scene, proposals, truth, cutoff, args.review_budget)
            record.update(**metrics, selected=metrics["projected"]["fixed"]["predicted_events"])
            group, flags = _paired_rows(scene, name, proposals, truth, metrics, frames, reference)
            points.extend(group)
            events.extend(flags)
        methods[name] = record
    summary = dict(
        scene=scene,
        first_frame=first,
        frames=frames,
        truth=len(truth),
        truth_sha256=sha256(args.truth),
        criteria=CRITERIA if events else None,
        reference=args.run[0][0],
        methods=methods,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(pd.DataFrame(points), args.output / "points.csv")
    if events:
        write_table(pd.concat(events, ignore_index=True), args.output / "events.parquet")
    write_json(summary, args.output / "summary.json")


if __name__ == "__main__":
    main()
