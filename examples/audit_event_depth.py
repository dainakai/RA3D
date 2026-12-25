"""Check a first-plane conversion on fully annotated scenes with one-to-one matching."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ra3d._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from ra3d.evaluation import event_curve
from ra3d.io import read_table, require_columns, write_json


def compare(tables, truths, target_recall=0.90):
    """Use one fixed set of projected matches for both depth-error summaries."""
    if not 0 < target_recall <= 1:
        raise ValueError("Target recall must lie in (0, 1]")
    originals = {}
    for scene, table in tables.items():
        require_columns(
            table,
            ["z_um", "model_z_um", "depth_shift_um", "model_first_plane_um", "measurement_first_plane_um"],
            name="aligned predictions",
            finite=True,
        )
        require_columns(truths[scene], ["z_um"], name="event truth", finite=True)
        for data in (table, truths[scene]):
            for key in ("synth_seed", "scene_id"):
                if key in data and not data[key].eq(scene).all():
                    raise ValueError(f"Unexpected {key} in scene {scene}")
        shift = table.measurement_first_plane_um - table.model_first_plane_um
        if (
            table.model_first_plane_um.nunique() > 1
            or table.measurement_first_plane_um.nunique() > 1
            or not np.allclose(shift, table.depth_shift_um, rtol=0, atol=1e-8)
            or not np.allclose(table.model_z_um + shift, table.z_um, rtol=0, atol=1e-8)
        ):
            raise ValueError(f"Inconsistent first-plane conversion in scene {scene}")
        originals[scene] = table.assign(z_um=table.model_z_um)
    curve, xy = event_curve(tables, truths)
    selected = curve[curve.recall.ge(target_recall)]
    result = {
        "scenes": sorted(tables),
        "target_recall": target_recall,
        "truth_events": xy["truth_events"],
        "predicted_events": xy["predicted_events"],
        "projected_ap": xy["event_ap"],
        "maximum_recall": xy["maximum_recall"],
        "cutoff": None if selected.empty else selected.iloc[0].to_dict(),
    }
    errors = []
    if not selected.empty:
        for scene, table in tables.items():
            keep = table.score.ge(result["cutoff"]["threshold"])
            events = (
                table.loc[keep].sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
            )
            actual = truths[scene].reset_index(drop=True)
            if "collision_event_id" not in actual:
                actual = actual.assign(collision_event_id=np.arange(len(actual)))
            edges = candidate_truth_adjacency(events.assign(z_um=0.0), actual.assign(z_um=0.0))
            pairs, _ = incremental_maximum_matching(range(len(events)), edges)
            observed = events.iloc[list(pairs)][["model_z_um", "z_um"]].to_numpy(float)
            errors.append(observed - actual.iloc[list(pairs.values())].z_um.to_numpy(float)[:, None])
        errors = np.concatenate(errors)
        if len(errors) != result["cutoff"]["matched_events"]:
            raise RuntimeError("Projected match count changed during depth audit")
    for index, (name, predictions) in enumerate((("original", originals), ("aligned", tables))):
        _, strict = event_curve(
            predictions,
            truths,
            projected_xy=False,
            frame_tolerance=2,
            xy_tolerance_um=100,
            z_tolerance_um=500,
        )
        result[name] = {
            "strict_3d_ap": strict["event_ap"],
            "median_z_error_um": None if selected.empty else float(np.median(errors[:, index])),
            "median_abs_z_error_um": None if selected.empty else float(np.median(abs(errors[:, index]))),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", action="append", nargs=3, metavar=("ID", "ALIGNED", "TRUTH"), required=True
    )
    parser.add_argument("--target-recall", default=0.90, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    tables, truth = {}, {}
    for key, events, labels in args.scene:
        scene = int(key)
        if scene in tables:
            parser.error(f"Duplicate scene {scene}")
        tables[scene], truth[scene] = read_table(events), read_table(labels)
    result = compare(tables, truth, args.target_recall)
    write_json(result, args.output)
    print(result)


if __name__ == "__main__":
    main()
