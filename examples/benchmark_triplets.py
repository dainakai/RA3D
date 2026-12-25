"""Time three complete CPU pipelines on an identical raw acquisition and check repeatability."""

from __future__ import annotations

import argparse
import gc
from itertools import permutations
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.io import sha256, write_json
from ra3d.track_model import infer_tracks
from ra3d.triplet_model import infer_triplets


def benchmark(
    *,
    tracks,
    candidate_tracks,
    trajectory,
    triplets,
    scene_id,
    calibration,
    units,
    output,
    cpu_threads=4,
    repeats=6,
):
    """Rotate all six orders. Combined runs generate their own compact trajectory input."""
    if repeats < 1 or cpu_threads < 1:
        raise ValueError("Use positive repeat and thread counts")
    if output.exists():
        raise FileExistsError("Choose a fresh timing report path")
    output.parent.mkdir(exist_ok=True, parents=True)
    hashes = {
        k: sha256(v)
        for k, v in dict(
            raw=candidate_tracks,
            smoothed=tracks,
            trajectory=trajectory / "trajectory.json",
            triplets=triplets / "triplets.json",
        ).items()
    }
    common = dict(scene_id=scene_id, units=units, cpu_threads=cpu_threads)
    projection = EventProjection(**vars(calibration), blend_xy=True)
    methods = ("trajectory", "triplets", "combined")
    results = {key: dict(passes=[]) for key in methods}
    orders = list(permutations(methods))
    for rep in range(repeats + 1):
        for position, method in enumerate(orders[(rep - 1) % len(orders)], start=1):
            with TemporaryDirectory(prefix="run-", dir=output.parent) as folder:
                root = Path(folder)
                dest = root / "result"
                base = root / "base" if method == "combined" else None
                gc.collect()
                start = perf_counter()
                if method != "triplets":
                    reference = infer_tracks(
                        tracks,
                        trajectory,
                        base or dest,
                        candidate_tracks=candidate_tracks,
                        projection=projection,
                        compact=base is not None,
                        **common,
                    )
                    run = reference
                if method != "trajectory":
                    run = infer_triplets(
                        candidate_tracks, triplets, dest, base_run=base, calibration=calibration, **common
                    )
                elapsed = perf_counter() - start
                if method != "triplets" and (
                    reference["input_tracks_sha256"] != hashes["smoothed"]
                    or reference["candidate_tracks_sha256"] != hashes["raw"]
                    or reference["model_sha256"] != hashes["trajectory"]
                ):
                    raise ValueError("Trajectory model or input changed during the benchmark")
                if method != "trajectory" and (
                    run["input_tracks_sha256"] != hashes["raw"] or run["model_sha256"] != hashes["triplets"]
                ):
                    raise ValueError("Triplet model or input changed during the benchmark")
                digest = sha256(dest / "predictions.csv")
                record = results[method]
                if not rep:
                    record.update(warmup_seconds=elapsed, rows=run["rows"], predictions_csv_sha256=digest)
                else:
                    if record["predictions_csv_sha256"] != digest:
                        raise ValueError(f"Predictions changed across repeats of {method}")
                    record["passes"].append(dict(repeat=rep, order=position, wall_seconds=elapsed))
                print(method, rep, round(elapsed, 3), run["rows"], flush=True)
    for record in results.values():
        record["median_seconds"] = median(row["wall_seconds"] for row in record["passes"])
    report = dict(
        scene_id=scene_id,
        units=vars(units),
        projection=vars(projection),
        cpu_threads=cpu_threads,
        versions=dict(
            python=platform.python_version(),
            pandas=pd.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
        ),
        sha256=hashes,
        results=results,
    )
    write_json(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tracks", "candidate-tracks", "trajectory", "triplets", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--measurement-first-plane-um", type=float, required=True)
    parser.add_argument("--event-origin-um", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=4)
    for key, value in vars(Units()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = vars(parser.parse_args())
    args["units"] = Units(**{key: args.pop(key) for key in vars(Units())})
    args["calibration"] = DepthCalibration(
        args.pop("measurement_first_plane_um"), args.pop("event_origin_um")
    )
    data = benchmark(**args)
    print({k: r["median_seconds"] for k, r in data["results"].items()})


if __name__ == "__main__":
    main()
