"""Compare saved predictions on one fully labeled recording at preselected cutoffs and equal budgets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from recall_by_size import CRITERIA, match_prefixes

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


def _errors(scene, name, selection, proposals, truth, matched):
    """Use the projected assignment so a large axial error cannot disqualify itself."""
    rows = matched[matched >= 0]
    pred = proposals.iloc[rows]
    actual = truth.iloc[np.flatnonzero(matched >= 0)]
    # Subtract integer frame numbers before converting, even with a large frame offset.
    dt = np.fromiter(
        (int(a) - int(b) for a, b in zip(pred.candidate_frame, actual.frame, strict=True)), dtype=np.int64
    )
    xyz = ["x_um", "y_um", "z_um"]
    delta = pred[xyz].to_numpy(float) - actual[xyz].to_numpy(float)
    if not np.isfinite(delta).all():
        raise ValueError("Position differences must be finite")
    return pd.DataFrame(
        dict(
            scene_id=scene,
            method=name,
            selection=selection,
            collision_event_id=actual.collision_event_id.to_numpy(),
            prediction_row=pred.index.to_numpy(),
            dt_frames=dt,
            xy_um=np.hypot(delta[:, 0], delta[:, 1]),
            dz_um=delta[:, 2],
        )
    )


def _error_summary(rows):
    result = dict(
        matches=len(rows),
        over_500_um=int(rows.dz_um.abs().gt(500).sum()),
        over_5000_um=int(rows.dz_um.abs().gt(5000).sum()),
    )
    for key in ("dt_frames", "xy_um", "dz_um"):
        values = rows[key].to_numpy(float)
        errors = np.abs(values)
        result[key] = (
            dict(
                median=np.median(values),
                median_abs=np.median(errors),
                mean_abs=np.mean(errors),
                p95_abs=np.quantile(errors, 0.95),
            )
            if len(values)
            else None
        )
    return result


def _localization(errors, panel):
    """Restrict the paired comparison to shared truth IDs separately at each cutoff."""
    selections = {}
    pairs = []
    for selection, tables in errors.items():
        shared = set.intersection(*(set(tables[key].collision_event_id) for key in panel))
        methods, common = {}, {}
        for name, rows in tables.items():
            methods[name] = _error_summary(rows)
            mask = rows.collision_event_id.isin(shared) & (name in panel)
            pairs.append(rows.assign(shared_panel=mask))
            if name in panel:
                common[name] = _error_summary(rows.loc[mask])
        selections[selection] = dict(shared=len(shared), methods=methods, common=common)
    return dict(gate="projected", panel=panel, selections=selections), pd.concat(pairs, ignore_index=True)


def _paired_rows(scene, name, proposals, truth, metrics, frames, reference, errors):
    points = []
    flags = []
    selections = {"fixed": {key: stats["fixed"] for key, stats in metrics.items()}}
    for i, point in enumerate(metrics["projected"]["budgets"]):
        selections[f"budget_{point['budget']}"] = {key: stats["budgets"][i] for key, stats in metrics.items()}
    matches, counts = match_prefixes(
        scene, proposals, truth, {k: v["projected"]["threshold"] for k, v in selections.items()}
    )
    for selection, methods in selections.items():
        threshold = methods["projected"]["threshold"]
        assigned = matches[selection]
        rows = pd.DataFrame(
            dict(
                scene_id=scene,
                collision_event_id=truth.collision_event_id.to_numpy(),
                projected_selected=assigned["projected"] >= 0,
                strict_selected=assigned["strict"] >= 0,
                frame=truth.frame.to_numpy(),
                method=name,
                selection=selection,
            )
        )
        if errors is not None:
            errors.setdefault(selection, {})[name] = _errors(
                scene, name, selection, proposals, truth, assigned["projected"]
            )
        for protocol, point in methods.items():
            found = rows[f"{protocol}_selected"].to_numpy()
            if (
                point["threshold"] != threshold
                or counts[selection] != point["predicted_events"]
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
                    reviews_per_1000_frames=counts[selection] * 1000 / frames,
                    gained=int((delta > 0).sum()),
                    lost=int((delta < 0).sum()),
                )
            )
        flags.append(rows)
    return points, flags


def _by_depth(events, truth, bounds):
    """Partition truth after budget selection and matching across the entire depth range."""
    low, high = bounds
    depth = truth.z_um.to_numpy(float)
    inside = (depth >= low) & (depth <= high)
    regions = {"inside": inside, "outside": ~inside, "front": depth < low, "back": depth > high}
    result = []
    for group in events:
        group["truth_z_um"] = depth
        group["inside_common_depth"] = inside
        for protocol in CRITERIA:
            selected = group[f"{protocol}_selected"].to_numpy()
            delta = group[f"{protocol}_delta"].to_numpy()
            for region, mask in regions.items():
                n = int(mask.sum())
                found = int((mask & selected).sum())
                gained = int((mask & (delta > 0)).sum())
                result.append(
                    dict(
                        method=group.method.iloc[0],
                        selection=group.selection.iloc[0],
                        protocol=protocol,
                        region=region,
                        truth_events=n,
                        matched_events=found,
                        recall=found / n if n else None,
                        shared=found - gained,
                        gained=gained,
                        lost=int((mask & (delta < 0)).sum()),
                    )
                )
    return pd.DataFrame(result)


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
        "--score-frames",
        type=int,
        nargs=2,
        metavar=("FIRST", "STOP"),
        help="Keep only truth and estimated contact frames in [FIRST, STOP) before ranking",
    )
    parser.add_argument(
        "--common-depth-um",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Break down matches by truth depth in the inclusive shared interval after ranking",
    )
    parser.add_argument(
        "--localization",
        nargs="*",
        metavar="NAME",
        help="Save location errors on projected matches. Compare shared events across named runs or all runs.",
    )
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
    if args.negative_control and (args.common_depth_um or args.score_frames):
        parser.error("Use the full negative control without event subgroups")
    if args.common_depth_um:
        low, high = args.common_depth_um
        if not np.isfinite([low, high]).all() or low > high:
            parser.error("Supply finite, ordered bounds for the shared depth interval")
    if args.score_frames:
        start, stop = args.score_frames
        if not args.first_frame <= start < stop <= args.first_frame + args.frames:
            parser.error("Supply a nonempty scoring interval within the recording")
    errors = None
    if args.localization is not None:
        if args.negative_control:
            parser.error("Localization requires annotated mergers")
        names = [name for name, _, _ in args.run]
        panel = args.localization or names
        if len(set(panel)) != len(panel) or set(panel) - set(names):
            parser.error("Use distinct --run names for the shared localization comparison")
        errors = {}
    if len(set(args.review_budget)) != len(args.review_budget) or any(k < 0 for k in args.review_budget):
        parser.error("Supply distinct nonnegative review budgets")
    truth = read_table(args.truth)
    if truth.empty != args.negative_control:
        parser.error(
            "Use --negative-control only with verified empty truth. Otherwise supply annotated mergers."
        )
    scene, first, frames = args.scene_id, args.first_frame, args.frames
    _check_recording(truth, scene, first, frames, "frame")
    scored_frames = frames
    if args.score_frames:
        truth = truth.loc[pd.to_numeric(truth.frame).between(start, stop - 1)]
        if truth.empty:
            parser.error("No annotated mergers in the scoring interval")
        scored_frames = stop - start
    methods, reference, points, events = {}, {}, [], []
    for name, path, value in args.run:
        if not name.strip() or name in methods:
            parser.error("Use a unique nonempty name for each run")
        cutoff = float(value)
        proposals = read_table(path).reset_index(drop=True)
        audit = _check_recording(
            proposals,
            scene,
            first,
            frames,
            "candidate_frame",
            allow_corrected_times=not args.negative_control,
        )
        if args.score_frames:
            audit["recording_proposals"] = len(proposals)
            proposals = proposals.loc[pd.to_numeric(proposals.candidate_frame).between(start, stop - 1)]
        record = dict(predictions_sha256=sha256(path), proposals=len(proposals), threshold=cutoff, **audit)
        if args.negative_control:
            result = negative_control(proposals, truth, frames=frames, first_frame=first, thresholds=[cutoff])
            point = result["operating_points"][0]
            record.update(negative=result, selected=point["unmatched_reviews"])
            points.append(dict(method=name, selection="fixed", protocol="negative_control", **point))
        else:
            metrics = _evaluate(scene, proposals, truth, cutoff, args.review_budget)
            record.update(**metrics, selected=metrics["projected"]["fixed"]["predicted_events"])
            group, flags = _paired_rows(
                scene, name, proposals, truth, metrics, scored_frames, reference, errors
            )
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
    if errors is not None:
        localization, pairs = _localization(errors, panel)
    if args.score_frames:
        summary["score_frames"] = dict(first=start, stop=stop, frames=scored_frames)
    if args.common_depth_um:
        summary["common_depth_um"] = args.common_depth_um
        depth = _by_depth(events, truth, args.common_depth_um)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(pd.DataFrame(points), args.output / "points.csv")
    if events:
        write_table(pd.concat(events, ignore_index=True), args.output / "events.parquet")
    if args.common_depth_um:
        write_table(depth, args.output / "depth.csv")
    if errors is not None:
        write_table(pairs, args.output / "pairs.parquet")
        write_json(localization, args.output / "localization.json")
    write_json(summary, args.output / "summary.json")


if __name__ == "__main__":
    main()
