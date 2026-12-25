"""Compare two fitted trajectory detectors on the same observation tables.

Each pass loads weights and tracks, detects events and writes a fresh review
directory. The timer excludes interpreter startup, verification and cleanup.
Compare event metrics separately on a scene reserved before fitting.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

from ra3d.config import Units
from ra3d.io import sha256, write_json
from ra3d.track_model import infer_tracks


def benchmark(
    *,
    tracks,
    candidate_tracks,
    reference,
    alternative,
    output,
    scene_id,
    units,
    cpu_threads,
    repeats,
    reference_tree_device="cpu",
    alternative_tree_device="cpu",
):
    if cpu_threads < 1 or repeats < 1:
        raise ValueError("Choose positive CPU thread and repeat counts")
    if output.exists():
        raise FileExistsError(f"Choose a fresh report path: {output}")
    if not tracks.is_file() or not candidate_tracks.is_file():
        raise ValueError("Use two track files so both can be checked by their content hashes")
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = {"input_tracks_sha256": sha256(tracks), "candidate_tracks_sha256": sha256(candidate_tracks)}
    models = {"reference": reference, "alternative": alternative}
    devices = {"reference": reference_tree_device, "alternative": alternative_tree_device}
    results = {name: {"passes": [], "tree_device": devices[name]} for name in models}
    order = list(models)
    for rep in range(repeats + 1):
        # Warm up both methods, then alternate the first method of each pair.
        order.reverse()
        for name in order:
            with TemporaryDirectory(dir=output.parent, prefix="ra3d-bench-") as directory:
                gc.collect()
                start = perf_counter()
                run = infer_tracks(
                    tracks,
                    models[name],
                    Path(directory),
                    candidate_tracks=candidate_tracks,
                    scene_id=scene_id,
                    cpu_threads=cpu_threads,
                    units=units,
                    **({} if devices[name] == "cpu" else {"tree_device": devices[name]}),
                )
                wall = perf_counter() - start
                if any(run[k] != v for k, v in inputs.items()):
                    raise ValueError("Trajectory inputs changed during the benchmark")
                digest = sha256(Path(directory) / "predictions.csv")
                item = results[name]
                if rep == 0:
                    item.update(
                        schema=run["model_schema"],
                        model_sha256=run["model_sha256"],
                        predictions_csv_sha256=digest,
                        counts=run["audit"],
                        warmup_wall_seconds=wall,
                    )
                elif digest != item["predictions_csv_sha256"] or run["model_sha256"] != item["model_sha256"]:
                    raise ValueError(f"Model or predictions changed across repeated runs of {name}")
                else:
                    item["passes"].append(
                        {
                            "pair": rep,
                            "first": name == order[0],
                            "compute_seconds": run["compute_seconds"],
                            "wall_seconds": wall,
                        }
                    )
                print(
                    f"{name} {'warmup' if rep == 0 else rep}  {wall:.3f} s  {run['rows']} proposals",
                    flush=True,
                )
    ref, alt = results["reference"], results["alternative"]
    if (
        ref["model_sha256"] == alt["model_sha256"]
        and ref["predictions_csv_sha256"] != alt["predictions_csv_sha256"]
    ):
        raise ValueError("The two devices returned different predictions for the same model")
    ratios = {}
    for metric in ("wall_seconds", "compute_seconds"):
        key = "median_" + metric
        for item in results.values():
            item[key] = median(entry[metric] for entry in item["passes"])
        ratios[metric] = results["reference"][key] / results["alternative"][key]
    report = {
        "scene_id": scene_id,
        "units": vars(units),
        "cpu_threads": cpu_threads,
        "repeats_per_model": repeats,
        "warmup_runs_per_model": 1,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        **inputs,
        **results,
        "reference_over_alternative": ratios,
    }
    if any(device != "cpu" for device in devices.values()):
        import torch
        import triton

        report["versions"].update(torch=str(torch.__version__), triton=triton.__version__)
        report["gpus"] = {
            d: torch.cuda.get_device_name(d) for d in sorted(set(devices.values())) if d != "cpu"
        }
    write_json(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["tracks", "candidate-tracks", "reference", "alternative", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-tree-device", default="cpu")
    parser.add_argument("--alternative-tree-device", default="cpu")
    parser.add_argument("--pixel-pitch-um", type=float, default=10.0)
    parser.add_argument("--slice-spacing-um", type=float, default=100.0)
    parser.add_argument("--fps", type=float, default=4000.0)
    parser.add_argument("--image-size-px", type=int, default=1024)
    args = vars(parser.parse_args())
    args["units"] = Units(**{name: args.pop(name) for name in vars(Units())})
    result = benchmark(**args)
    print("Median wall time, reference / alternative", result["reference_over_alternative"]["wall_seconds"])


if __name__ == "__main__":
    main()
