"""Compare localization on proposals supported by both parent IDs and the merged child."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ra3d.config import GEOMETRY_COLUMNS, KEY_COLUMNS
from ra3d.io import read_table, require_columns, require_integer, require_unique, sha256, write_json

_EVENT = "collision_event_id"
_PARTICLE = "source_particle_id"
_TRACK = "observed_track_id"
_PARENT_IDS = ["parent1_id", "parent2_id"]
_RAW = [f"{key}_raw" for key in ["candidate_frame", *GEOMETRY_COLUMNS]]


def _support(truth, mapping, roles, start, stop):
    """Count distinct identity matches for each track and event role."""
    targets = truth[[_EVENT, "frame", *roles]].rename(columns={"frame": "contact"})
    targets = targets.melt(id_vars=[_EVENT, "contact"], var_name="role", value_name=_PARTICLE)
    use = mapping.loc[mapping[_PARTICLE].isin(targets[_PARTICLE]), ["frame", _TRACK, _PARTICLE]]
    rows = use.merge(targets, on=_PARTICLE, validate="many_to_one")
    valid = (rows.frame - rows.contact).between(start, stop)
    keys = [_EVENT, _TRACK, "role"]
    counts = rows.loc[valid].groupby(keys).size().reset_index(name="observations")
    return counts.loc[counts.observations >= 2, keys]


def _eligible(proposals, truth, mapping):
    """Choose one original proposal for each well-observed simulation event."""
    parents = _support(truth, mapping, _PARENT_IDS, -12, -1)
    child = _support(truth, mapping, ["child_id"], 0, 11)
    left = parents.rename(columns={_TRACK: "vanished_track_id", "role": "vanished_role"})
    right = parents.merge(child.drop(columns="role"), on=[_EVENT, _TRACK]).rename(
        columns={_TRACK: "survivor_track_id", "role": "survivor_role"}
    )
    pairs = left.merge(right, on=_EVENT)
    pairs = pairs.loc[
        pairs.vanished_role.ne(pairs.survivor_role) & pairs.vanished_track_id.ne(pairs.survivor_track_id)
    ]
    pair_keys = KEY_COLUMNS[:2]
    pairs = pairs[[_EVENT, *pair_keys]].drop_duplicates().merge(truth[[_EVENT, "frame"]], on=_EVENT)
    options = proposals[["candidate_id", *pair_keys, "candidate_frame_raw", "proposal_score"]].merge(
        pairs, on=pair_keys
    )
    options = options.loc[(options.candidate_frame_raw - options.frame).abs() <= 14]
    # A candidate that could represent two different mergers is ambiguous.
    options = options.loc[~options.candidate_id.duplicated(keep=False)]
    return options.sort_values(["proposal_score", "candidate_id"], ascending=[False, True]).drop_duplicates(
        _EVENT
    )


def paired_errors(reference, alternative, truth, mapping):
    """Return one error row per selected event. Selection never reads either final score or center."""
    require_integer(truth, [_EVENT, "frame", *_PARENT_IDS, "child_id"], name="truth")
    require_unique(truth, [_EVENT], name="truth")
    require_columns(truth, GEOMETRY_COLUMNS, name="truth", finite=True)
    require_integer(mapping, ["frame", _TRACK, _PARTICLE], name="mapping")
    for key in (_TRACK, _PARTICLE):
        require_unique(mapping, ["frame", key], name="mapping")
    scenes = set()
    for table in (reference, alternative, truth, mapping):
        for column in ("synth_seed", "scene_id"):
            if column in table:
                require_integer(table, [column])
                scenes.update(table[column].unique())
    if len(scenes) > 1:
        raise ValueError("Use predictions and identity records from one scene")
    rows = []
    for predictions in (reference, alternative):
        require_unique(predictions, ["candidate_id"], name="proposals")
        require_integer(predictions, [*KEY_COLUMNS, "candidate_frame_raw"], name="proposals")
        require_columns(
            predictions, [*GEOMETRY_COLUMNS, *_RAW, "proposal_score"], name="proposals", finite=True
        )
        if predictions.candidate_id.isna().any():
            raise ValueError("Missing proposal identifier")
        rows.append(predictions.set_index("candidate_id").sort_index())
    common = [*KEY_COLUMNS[:2], *_RAW, "proposal_score"]
    if not rows[0][common].equals(rows[1][common]):
        raise ValueError("These runs do not share the same original proposals and scores")
    chosen = _eligible(reference, truth, mapping)
    if chosen.empty:
        raise ValueError("No proposal has sufficient parent and child identity support")
    target = truth.set_index(_EVENT).loc[chosen[_EVENT]]
    result = chosen[[_EVENT, "candidate_id"]].reset_index(drop=True)
    for name, frame in zip(("reference", "alternative"), rows, strict=True):
        estimated = frame.loc[chosen.candidate_id]
        delta = estimated[GEOMETRY_COLUMNS].to_numpy(float) - target[GEOMETRY_COLUMNS].to_numpy(float)
        result[name + "_frames"] = abs(
            estimated.candidate_frame.to_numpy(np.int64) - target.frame.to_numpy(np.int64)
        )
        result[name + "_xy_um"] = np.hypot(delta[:, 0], delta[:, 1])
        result[name + "_z_um"] = abs(delta[:, 2])
    return result


def summarize(pairs, total):
    report = {"truth_events": total, "paired_events": len(pairs)}
    for quantity in ("frames", "xy_um", "z_um"):
        a, b = (pairs[f"{label}_{quantity}"] for label in ("reference", "alternative"))
        comparison = {
            "smaller": int((b < a).sum()),
            "same": int((b == a).sum()),
            "larger": int((b > a).sum()),
        }
        for key, values in (("reference", a), ("alternative", b)):
            comparison[key] = {"mean": values.mean(), "median": values.median(), "p90": values.quantile(0.90)}
            if quantity == "frames":
                comparison[key].update(exact=int((values == 0).sum()), within_one=int((values <= 1).sum()))
        report[quantity] = comparison
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ["reference", "alternative", "truth", "mapping"]
    for name in keys:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    files = {key: getattr(args, key) for key in keys}
    tables = {key: read_table(path) for key, path in files.items()}
    pairs = paired_errors(**tables)
    result = summarize(pairs, len(tables["truth"]))
    result["sha256"] = {key: sha256(path) for key, path in files.items()}
    write_json(result, args.output)
    print(f"Compared {len(pairs)} of {len(tables['truth'])} events. See {args.output}.")


if __name__ == "__main__":
    main()
