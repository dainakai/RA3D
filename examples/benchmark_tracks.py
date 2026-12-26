"""Compare trajectory or triplet detectors on the same observation tables.

Each pass loads weights and tracks, detects events and writes a fresh review
or compact directory. The timer excludes interpreter startup, verification and cleanup.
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
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.io import sha256, write_json
from ra3d.track_model import infer_tracks
from ra3d.triplet_model import infer_triplets


def benchmark(
    *,
    tracks,
    candidate_tracks=None,
    triplet_calibration=None,
    blend_velocity=False,
    projection=None,
    reference,
    alternative,
    output,
    scene_id,
    units,
    cpu_threads,
    repeats,
    reference_tree_device="cpu",
    alternative_tree_device="cpu",
    reference_onset_model=None,
    alternative_onset_model=None,
    reference_rescorer=None,
    alternative_rescorer=None,
    reference_compact=False,
    alternative_compact=False,
    reference_downrank_duplicates=False,
    alternative_downrank_duplicates=False,
):
    if cpu_threads < 1 or repeats < 1:
        raise ValueError("Choose positive CPU thread and repeat counts")
    if output.exists():
        raise FileExistsError(f"Choose a fresh report path: {output}")
    if not tracks.is_file():
        raise ValueError("Use a track file so it can be checked by its content hash")
    inputs = {"input_tracks_sha256": sha256(tracks)}
    extras = {
        "reference": dict(onset_model=reference_onset_model, rescorer=reference_rescorer),
        "alternative": dict(onset_model=alternative_onset_model, rescorer=alternative_rescorer),
    }
    extras = {name: {k: v for k, v in paths.items() if v is not None} for name, paths in extras.items()}
    ranking = {"reference": reference_downrank_duplicates, "alternative": alternative_downrank_duplicates}
    if triplet_calibration is None:
        if any(ranking.values()):
            raise ValueError("Duplicate ranking requires --triplets")
        if any(extras.values()):
            raise ValueError("Onset and rescorer models require --triplets")
        if blend_velocity:
            raise ValueError("--blend-velocity requires --triplets")
        if candidate_tracks is None or not candidate_tracks.is_file():
            raise ValueError("Supply a raw candidate track file for the trajectory models")
        inputs["candidate_tracks_sha256"] = sha256(candidate_tracks)
        infer = infer_tracks
        options = {"candidate_tracks": candidate_tracks, "projection": projection}
    else:
        if projection is not None:
            raise ValueError("Trajectory projection is incompatible with --triplets")
        if candidate_tracks is not None:
            raise ValueError("Triplet models use just one raw track file")
        infer = infer_triplets
        options = {"calibration": triplet_calibration, "blend_velocity": blend_velocity}
        for side, enabled in ranking.items():
            if enabled:
                extras[side]["downrank_duplicates"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    models = {"reference": reference, "alternative": alternative}
    devices = {"reference": reference_tree_device, "alternative": alternative_tree_device}
    compact = {"reference": reference_compact, "alternative": alternative_compact}
    results = {name: {"passes": [], "tree_device": devices[name]} for name in models}
    order = list(models)
    for rep in range(repeats + 1):
        # Warm up both methods, then alternate the first method of each pair.
        order.reverse()
        for name in order:
            with TemporaryDirectory(dir=output.parent, prefix="ra3d-bench-") as directory:
                gc.collect()
                start = perf_counter()
                run = infer(
                    tracks,
                    models[name],
                    Path(directory),
                    **options,
                    **extras[name],
                    scene_id=scene_id,
                    cpu_threads=cpu_threads,
                    compact=compact[name],
                    units=units,
                    **({} if devices[name] == "cpu" else {"tree_device": devices[name]}),
                )
                wall = perf_counter() - start
                if any(run[k] != v for k, v in inputs.items()):
                    raise ValueError("Input tracks changed during the benchmark")
                folder = Path(directory)
                digest = sha256(folder / "predictions.parquet")
                if digest != run["predictions_sha256"]:
                    raise ValueError("Prediction file changed during the benchmark")
                csv = None if compact[name] else sha256(folder / "predictions.csv")
                item = results[name]
                supplements = {
                    key: run["audit"][key]["weights_sha256"]
                    for key in ("onset", "rescorer")
                    if key in run["audit"]
                }
                if rep == 0:
                    item.update(
                        schema=run["model_schema"],
                        model_sha256=run["model_sha256"],
                        predictions_parquet_sha256=digest,
                        predictions_csv_sha256=csv,
                        output_mode=run["output_mode"],
                        table_bytes={
                            p.name: p.stat().st_size
                            for p in folder.iterdir()
                            if p.suffix in (".csv", ".parquet")
                        },
                        counts=run["audit"],
                        warmup_wall_seconds=wall,
                        **({"supplements": supplements} if supplements else {}),
                    )
                elif (
                    digest != item["predictions_parquet_sha256"]
                    or csv != item["predictions_csv_sha256"]
                    or run["model_sha256"] != item["model_sha256"]
                    or supplements != item.get("supplements", {})
                ):
                    raise ValueError(f"Model or predictions changed across repeated runs of {name}")
                else:
                    item["passes"].append(
                        {
                            "pair": rep,
                            "first": name == order[0],
                            "compute_seconds": (run if triplet_calibration is None else run["audit"])[
                                "compute_seconds"
                            ],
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
        and ref.get("supplements") == alt.get("supplements")
        and ranking["reference"] == ranking["alternative"]
        and (
            ref["predictions_parquet_sha256"] != alt["predictions_parquet_sha256"]
            or (not any(compact.values()) and ref["predictions_csv_sha256"] != alt["predictions_csv_sha256"])
        )
    ):
        raise ValueError("The two configurations returned different predictions for the same model")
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
    if triplet_calibration is not None:
        report["triplet_calibration"] = vars(triplet_calibration)
        report["blend_velocity"] = blend_velocity
        if any(ranking.values()):
            report["downrank_duplicates"] = ranking
    if projection is not None:
        report["projection"] = vars(projection)
    if any(device.startswith("cuda") for device in devices.values()):
        import torch
        import triton

        report["versions"].update(torch=str(torch.__version__), triton=triton.__version__)
        report["gpus"] = {
            d: torch.cuda.get_device_name(d) for d in sorted(set(devices.values())) if d.startswith("cuda")
        }
    write_json(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["tracks", "reference", "alternative", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidate-tracks", type=Path, help="Raw table accompanying smoothed --tracks")
    source.add_argument("--triplets", action="store_true", help="Use raw --tracks and two triplet models")
    parser.add_argument("--measurement-first-plane-um", type=float)
    parser.add_argument("--event-origin-um", type=float)
    parser.add_argument("--blend-velocity", action="store_true", help="Use triplet XY velocity correction")
    parser.add_argument("--blend-xy", action="store_true", help="Use trajectory XY projection")
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-tree-device", default="cpu")
    parser.add_argument("--alternative-tree-device", default="cpu")
    for side in ("reference", "alternative"):
        parser.add_argument(
            f"--{side}-downrank-duplicates",
            action="store_true",
            help=f"Lower the priority of repeat contacts for the {side} triplet detector",
        )
        parser.add_argument(
            f"--{side}-compact", action="store_true", help=f"Skip the {side} track copy and prediction CSV"
        )
        parser.add_argument(
            f"--{side}-onset-model", type=Path, help=f"Onset classifier for the {side} triplet detector"
        )
        parser.add_argument(
            f"--{side}-rescorer", type=Path, help=f"Proposal rescorer for the {side} triplet detector"
        )
    parser.add_argument("--pixel-pitch-um", type=float, default=10.0)
    parser.add_argument("--slice-spacing-um", type=float, default=100.0)
    parser.add_argument("--fps", type=float, default=4000.0)
    parser.add_argument("--image-size-px", type=int, default=1024)
    args = vars(parser.parse_args())
    args["units"] = Units(**{name: args.pop(name) for name in vars(Units())})
    first, origin = args.pop("measurement_first_plane_um"), args.pop("event_origin_um")
    blend_xy = args.pop("blend_xy")
    if args.pop("triplets"):
        if blend_xy:
            parser.error("--blend-xy requires --candidate-tracks")
        if first is None or origin is None:
            parser.error("--triplets requires --measurement-first-plane-um and --event-origin-um")
        args["triplet_calibration"] = DepthCalibration(first, origin)
    elif args["blend_velocity"]:
        parser.error("--blend-velocity requires --triplets")
    elif args["reference_downrank_duplicates"] or args["alternative_downrank_duplicates"]:
        parser.error("Duplicate ranking requires --triplets")
    elif any(
        args[f"{side}_{kind}"] is not None
        for side in ("reference", "alternative")
        for kind in ("onset_model", "rescorer")
    ):
        parser.error("Onset and rescorer models require --triplets")
    elif first is not None or origin is not None or blend_xy:
        if first is None or origin is None:
            parser.error("Projection requires --measurement-first-plane-um and --event-origin-um")
        args["projection"] = EventProjection(first, origin, blend_xy)
    result = benchmark(**args)
    print("Median wall time, reference / alternative", result["reference_over_alternative"]["wall_seconds"])


if __name__ == "__main__":
    main()
