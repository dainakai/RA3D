"""Pool tracking audits while keeping the truth, measurement and link denominators distinct."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ra3d.config import DEVELOPMENT_SEEDS
from ra3d.io import write_json

SETTINGS = (
    "first_frame",
    "stop_frame_exclusive",
    "xy_gate_px",
    "generated_volume_front_um",
    "reconstruction_first_um",
    "pixel_pitch_um",
    "slice_spacing_um",
    "slice_count",
    "depth_repair",
    "depth_source",
    "diameter_source",
    "phase_detector",
    "phase_iterations",
    "phase_fft_padding",
    "frozen_track_context",
)
SUPPORTS = ("common", "common_in_shared_z_range", "common_outside_shared_z_range")


def pool_errors(records):
    n = sum(r["n"] for r in records)
    if n == 0:
        return {"n": 0}
    result = {"n": n}
    for name in ("depth_um", "diameter_um"):
        if any(r["n"] != r[name]["n"] for r in records):
            raise ValueError("Inconsistent error denominator")
        result[name + "_mae"] = sum(r["n"] * r[name]["mae"] for r in records if r["n"]) / n
    return result


def pool_links(records):
    counts = {
        name: sum(r[name] for r in records)
        for name in (
            "true_edges",
            "predicted_edges",
            "correct_edges",
            "common_true_edges",
            "common_correct_edges",
        )
    }
    for metric, hits, total in (
        ("recall", "correct_edges", "true_edges"),
        ("precision", "correct_edges", "predicted_edges"),
        ("common_association_recall", "common_correct_edges", "common_true_edges"),
    ):
        counts[metric] = counts[hits] / counts[total] if counts[total] else None
    return counts


def summarize(audits):
    """Use observation-weighted MAE and micro-averaged endpoint counts."""
    if not audits:
        raise ValueError("At least one development scene is required")
    audits = sorted(audits, key=lambda r: r["seed"])
    seeds = [r["seed"] for r in audits]
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(DEVELOPMENT_SEEDS):
        raise ValueError("Supply one report per distinct development scene")
    settings = {key: audits[0][key] for key in SETTINGS}
    names = list(audits[0]["methods"])
    if set(names) not in ({"frozen", "phase"}, {"frozen", "phase", "control"}):
        raise ValueError("Expected a published baseline, phase run and optional control")
    for r in audits:
        if set(r["methods"]) != set(names) or set(r["reconstruction_first_um"]) != set(names):
            raise ValueError("All scenes must have the same measurement methods")
        different = [k for k, v in settings.items() if r[k] != v]
        if different:
            raise ValueError(f"Scene {r['seed']} uses different settings for {', '.join(different)}")
        counts = [r["methods"][k]["common"]["n"] for k in names]
        if counts != [r["common_observations"]] * len(names):
            raise ValueError("Inconsistent common observation counts")
    total = sum(r["truth_observations"] for r in audits)
    result = {
        "settings": settings,
        "seeds": seeds,
        "truth_observations": total,
        "common_observations": sum(r["common_observations"] for r in audits),
        "methods": {},
        "scenes": {},
    }
    for key in names:
        methods = [r["methods"][key] for r in audits]
        matched = sum(x["matched"] for x in methods)
        result["methods"][key] = {
            "detections": sum(x["detections"] for x in methods),
            "matched": matched,
            "coverage": matched / total,
            **{name: pool_errors([x[name] for x in methods]) for name in SUPPORTS},
            "adjacent_links": pool_links([x["adjacent_links"] for x in methods]),
            "endpoint_pairs": {
                str(lag): pool_links([x["endpoint_pairs"][str(lag)] for x in methods])
                for lag in (10, 30, 100)
            },
        }
    for r in audits:
        result["scenes"][str(r["seed"])] = {
            "truth_sha256": r["truth_sha256"],
            "trajectory_sha256": r["trajectory_sha256"],
            "common_observations": r["common_observations"],
            **{
                key: {
                    "depth_um_mae": v["common"]["depth_um"].get("mae"),
                    "diameter_um_mae": v["common"]["diameter_um"].get("mae"),
                    "adjacent_recall": v["adjacent_links"]["recall"],
                    "recall_100": v["endpoint_pairs"]["100"]["recall"],
                }
                for key, v in r["methods"].items()
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="One tracking.json per development scene")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    metrics = summarize([json.loads(p.read_text()) for p in args.reports])
    write_json(metrics, args.output)
    print(f"{len(metrics['seeds'])} scenes with {metrics['common_observations']:,} common observations")
    for label, items in metrics["methods"].items():
        print(label, items["common"], "Adjacent-link recall", items["adjacent_links"]["recall"])
