"""Check whether matched standalone events also identify both parents and the child."""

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
from ra3d.triplets import TRIPLET_IDS

CRITERIA = {
    "projected": dict(frame_tolerance=5, xy_tolerance_um=350.0, z_tolerance_um=None),
    "strict": dict(frame_tolerance=2, xy_tolerance_um=100.0, z_tolerance_um=500.0),
}


def audit_scene(scene, predictions, truth, mapping, threshold):
    """Match by location first. Never use the source identity to break a tie or change a match."""
    if not np.isfinite(threshold):
        raise ValueError("A finite score threshold is required")
    for name, table, keys in (
        ("predictions", predictions, ["parent_frame", "candidate_frame", *TRIPLET_IDS]),
        ("truth", truth, ["collision_event_id", "frame", "parent1_id", "parent2_id", "child_id"]),
        ("mapping", mapping, ["frame", "observed_track_id", "source_particle_id"]),
    ):
        require_integer(table, keys, name=name)
        for key in ("scene_id", "synth_seed"):
            if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
                raise ValueError(f"Unexpected {key} in {name} for scene {scene}")
    require_unique(mapping, ["frame", "observed_track_id"], name="mapping")
    require_unique(predictions, ["candidate_id"], name="predictions")
    require_unique(truth, ["collision_event_id"], name="truth")
    for table in (predictions, truth):
        require_columns(table, ["x_um", "y_um", "z_um"], finite=True)
    require_columns(predictions, ["score"], finite=True)
    if "identity_score" in predictions:
        require_columns(predictions, ["identity_score"], finite=True)
        if not predictions.identity_score.between(0, 1).all():
            raise ValueError("An identity score must be in [0, 1]")
    require_columns(predictions, ["method"])
    if not predictions.method.eq("triplets").fillna(False).all() or "triplet_action" in predictions:
        raise ValueError("Use standalone triplet predictions before fusion")
    child_time = "child_frame" if "child_frame" in predictions else "candidate_frame"
    require_integer(predictions, [child_time], name="predictions")
    if (
        predictions.parent_frame.ge(predictions[child_time]).any()
        or predictions.parent_frame.ge(predictions.candidate_frame).any()
    ):
        raise ValueError("Each pair must precede its child")
    if (
        predictions.small_parent_track_id.eq(predictions.large_parent_track_id).any()
        or truth.parent1_id.eq(truth.parent2_id).any()
    ):
        raise ValueError("Each pair must have distinct parents")
    selected = (
        predictions.loc[predictions.score.ge(threshold)]
        .sort_values("score", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    result = selected[["candidate_id", "score", "parent_frame", "candidate_frame", *TRIPLET_IDS]].copy()
    if child_time == "child_frame":
        result["child_frame"] = selected.child_frame
    if "identity_score" in selected:
        for key in ("identity_score", "x_um", "y_um", "z_um"):
            result[key] = selected[key]
    result["scene_id"] = scene
    result["new_child_track"] = selected.child_track_id.ne(
        selected.small_parent_track_id
    ) & selected.child_track_id.ne(selected.large_parent_track_id)
    source = mapping.set_index(["frame", "observed_track_id"]).source_particle_id.astype("Int64")
    for name, frame, track in zip(
        ("small", "large", "child"),
        ("parent_frame", "parent_frame", child_time),
        TRIPLET_IDS,
        strict=True,
    ):
        keys = pd.MultiIndex.from_arrays([selected[frame], selected[track]])
        result[name + "_source_id"] = source.reindex(keys).array
    a, b, c = result.small_source_id, result.large_source_id, result.child_source_id
    result["child_maps_to_parent"] = (a.eq(c) | b.eq(c)).fillna(False)
    return _assign(result, selected, truth)


def _assign(result, selected, truth):
    """Assign in the original collision score order, including when inspecting a subset."""
    a, b, c = result.small_source_id, result.large_source_id, result.child_source_id
    complete = a.notna() & b.notna() & c.notna()
    for name, criteria in CRITERIA.items():
        if criteria["z_tolerance_um"] is None:
            graph = candidate_truth_adjacency(
                selected.assign(z_um=0.0), truth.assign(z_um=0.0), **(criteria | dict(z_tolerance_um=0.0))
            )
        else:
            graph = candidate_truth_adjacency(selected, truth, **criteria)
        assigned, _ = incremental_maximum_matching(range(len(selected)), graph)
        match = (
            truth[["collision_event_id", "frame", "parent1_id", "parent2_id", "child_id"]]
            .astype("Int64")
            .reset_index(drop=True)
            .reindex([assigned.get(i, -1) for i in range(len(selected))])
            .reset_index(drop=True)
        )
        hit = match.collision_event_id.notna()
        pair = (a.eq(match.parent1_id) & b.eq(match.parent2_id)) | (
            a.eq(match.parent2_id) & b.eq(match.parent1_id)
        )
        child = c.eq(match.child_id)
        status = pd.Series("unmatched", index=result.index, dtype="string")
        status.loc[hit & ~complete] = "missing_mapping"
        known = hit & complete
        status.loc[known & pair & child] = "verified"
        status.loc[known & pair & ~child] = "wrong_child"
        status.loc[known & ~pair & child] = "wrong_parents"
        status.loc[known & ~pair & ~child] = "wrong_both"
        result[name + "_event_id"] = match.collision_event_id
        result[name + "_frame_error"] = selected.candidate_frame - match.frame
        result[name + "_identity"] = status
    return result


def counts(rows):
    result = dict(reviews=len(rows))
    for name in CRITERIA:
        status = rows[name + "_identity"]
        totals = {
            key: int(status.eq(key).sum())
            for key in [
                "unmatched",
                "missing_mapping",
                "verified",
                "wrong_child",
                "wrong_parents",
                "wrong_both",
            ]
        }
        result[name] = dict(
            **totals,
            matched=len(rows) - totals["unmatched"],
            exact_frame=int(rows[name + "_frame_error"].eq(0).sum()),
            unmatched_child_maps_to_parent=int((status.eq("unmatched") & rows.child_maps_to_parent).sum()),
        )
    return result


def _prefix(rows, key, budget):
    """Return a complete score prefix in the original row order. Never split a tied group."""
    values = rows[key].to_numpy(float)
    if budget >= len(rows):
        return rows, 0
    boundary = np.partition(values, len(rows) - budget - 1)[len(rows) - budget - 1]
    return rows.loc[values > boundary], int((values == boundary).sum())


def identity_budget(rows, truths, budget):
    """Compare two ways to choose observations from the same collision shortlist."""
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("The identity review budget must be a nonnegative integer")
    require_columns(rows, ["score", "identity_score"], name="v5 audit", finite=True)
    require_unique(rows, ["scene_id", "candidate_id"], name="v5 audit")
    if not rows.index.is_unique:
        raise ValueError("Audit rows require a unique index")
    report = dict(budget=int(budget), available=len(rows))
    indices = []
    for key in ("score", "identity_score"):
        chosen, next_size = _prefix(rows, key, int(budget))
        indices.append(chosen.index)
        rematched = []
        for scene, subset in chosen.groupby("scene_id", sort=False):
            ordered = subset.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
            rematched.append(_assign(ordered.copy(), ordered, truths[scene]))
        report[key] = dict(
            threshold=float(chosen[key].min()) if len(chosen) else None,
            unused=int(budget) - len(chosen),
            next_group_size=next_size,
            fixed=counts(chosen),
            rematched=counts(pd.concat(rematched, ignore_index=True) if rematched else chosen),
        )
    report["shared_reviews"] = len(indices[0].intersection(indices[1]))
    return report


def check_suggestions(scene, predictions, truth, mapping, threshold, original):
    """Substitute the proposed observation keys while holding the event assignment fixed."""
    from ra3d.triplet_support import SUGGESTED, validate_suggestions

    require_columns(predictions, SUGGESTED, name="predictions from --suggest-identities")
    validate_suggestions(predictions)
    table = predictions.copy()
    changed = table.suggested_identity_score.notna()
    for key in SUGGESTED:
        target = key.removeprefix("suggested_")
        dtype = float if target == "identity_score" else np.int64
        values = table[target].to_numpy(dtype, copy=True)
        values[changed.to_numpy()] = table.loc[changed, key].to_numpy(dtype)
        table[target] = values
    other = audit_scene(scene, table, truth, mapping, threshold)
    fixed = ["candidate_id", "score", "candidate_frame", *[k + "_event_id" for k in CRITERIA]]
    if not other[fixed].equals(original[fixed]):
        raise ValueError("Suggestion comparison must keep the same collision matches")
    other["used_suggestion"] = other.child_frame.ne(original.child_frame)
    return other


def suggestion_counts(original, other):
    report = dict(changed=int(other.used_suggestion.sum()), after=counts(other))
    for name in CRITERIA:
        before = original[name + "_identity"].eq("verified")
        after = other[name + "_identity"].eq("verified")
        report[name] = dict(gained=int((after & ~before).sum()), lost=int((before & ~after).sum()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        action="append",
        nargs=5,
        metavar=("ID", "PREDICTIONS", "TRUTH", "MAPPING", "THRESHOLD"),
        required=True,
    )
    parser.add_argument(
        "--identity-budget",
        type=int,
        nargs="+",
        help="Compare v5 identity and collision order within the selected rows, pooling all supplied scenes",
    )
    parser.add_argument(
        "--compare-suggestions",
        action="store_true",
        help="Evaluate the later observations from --suggest-identities at the same collision matches",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    parts, scenes, truths, alternatives = [], {}, {}, []
    for key, pred, truth, mapping, cutoff in args.scene:
        scene = int(key)
        if scene in scenes:
            parser.error(f"Duplicate scene {scene}")
        labels = read_table(truth)
        truths[scene] = labels
        events, sources = read_table(pred), read_table(mapping)
        rows = audit_scene(scene, events, labels, sources, float(cutoff))
        parts.append(rows)
        scenes[scene] = dict(
            threshold=float(cutoff),
            truth=len(labels),
            predictions_sha256=sha256(pred),
            truth_sha256=sha256(truth),
            mapping_sha256=sha256(mapping),
            **counts(rows),
        )
        if args.compare_suggestions:
            other = check_suggestions(scene, events, labels, sources, float(cutoff), rows)
            alternatives.append(other)
            scenes[scene]["suggestions"] = suggestion_counts(rows, other)
    rows = pd.concat(parts, ignore_index=True)
    report = dict(
        criteria=CRITERIA,
        scenes=scenes,
        truth=sum(v["truth"] for v in scenes.values()),
        overall=counts(rows),
        new_child_track=counts(rows.loc[rows.new_child_track]),
    )
    if args.identity_budget:
        report["identity_budgets"] = [identity_budget(rows, truths, n) for n in args.identity_budget]
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(rows, args.output / "events.parquet")
    if alternatives:
        other = pd.concat(alternatives, ignore_index=True)
        report["suggestions"] = suggestion_counts(rows, other)
        write_table(other, args.output / "with_suggestions.parquet")
    write_json(report, args.output / "summary.json")
    print(report["overall"])


if __name__ == "__main__":
    main()
