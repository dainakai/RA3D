"""Compare three compact CLI steps with infer-combined, including process startup and exit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import sha256, write_json


def _commands(args, folder, staged):
    models = args.models
    common = [
        "--scene-id",
        args.scene_id,
        "--measurement-first-plane-um",
        args.measurement_first_plane_um,
        "--event-origin-um",
        args.event_origin_um,
        "--pixel-pitch-um",
        args.pixel_pitch_um,
        "--slice-spacing-um",
        args.slice_spacing_um,
        "--fps",
        args.fps,
        "--image-size-px",
        args.image_size_px,
        "--cpu-threads",
        args.cpu_threads,
        "--tree-device",
        args.tree_device,
        "--compact",
    ]
    final = ["--tracks", args.tracks, "--output", folder / "combined", *common]
    if args.keep_alternatives:
        final.append("--keep-alternatives")
    if not staged:
        return [["infer-combined", "--models", models, "--selection", args.selection, *final]]
    smooth = folder / "smooth.parquet"
    base = folder / "base"
    backend = "native" if args.tree_device == "native" else "numpy"
    return [
        [
            "smooth",
            "--tracks",
            args.tracks,
            "--output",
            smooth,
            "--cpu-threads",
            args.cpu_threads,
            "--backend",
            backend,
            "--selection",
            args.selection,
        ],
        [
            "infer-tracks",
            "--tracks",
            smooth,
            "--candidate-tracks",
            args.tracks,
            "--model",
            models / "trajectory",
            "--rank-reference",
            models / "ranks",
            "--blend-xy",
            "--output",
            base,
            *common,
        ],
        [
            "infer-triplets",
            "--model",
            models / "contact-delayed",
            "--onset-model",
            models / "onset",
            "--blend-velocity",
            "--base-run",
            base,
            "--base-weight",
            "0.2",
            *final,
        ],
    ]


def _measure(args, folder, staged):
    times = {}
    for step in _commands(args, folder, staged):
        command = [sys.executable, "-m", "ra3d", *map(str, step)]
        start = perf_counter()
        subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
        times[step[0]] = perf_counter() - start
    out = folder / "combined"
    record = json.loads((out / "run.json").read_bytes())
    trajectory = (
        json.loads((folder / "base/run.json").read_bytes()) if staged else record["audit"]["trajectory"]
    )
    digest = sha256(out / "predictions.parquet")
    if digest != record["predictions_sha256"]:
        raise ValueError("Saved prediction checksum mismatch")
    checks = dict(
        input_sha256=record["input_tracks_sha256"],
        trajectory_input_sha256=trajectory["candidate_tracks_sha256"],
        predictions_sha256=digest,
        rows=record["rows"],
        triplet_model_sha256=record["model_sha256"],
        triplet_export=record.get("deployment"),
        onset_sha256=record["audit"]["onset"]["weights_sha256"],
        trajectory_model_sha256=trajectory["model_sha256"],
        trajectory_export=trajectory.get("deployment"),
        ranks_sha256=trajectory["audit"]["rank_reference"]["scores_sha256"],
    )
    files = [f for f in folder.rglob("*") if f.is_file()]
    return checks, dict(
        step_seconds=times,
        seconds=sum(times.values()),
        files=len(files),
        output_bytes=sum(f.stat().st_size for f in files),
    )


def benchmark(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new report path: {args.output}")
    if args.repeats < 1 or args.cpu_threads < 1 or not args.tracks.is_file():
        raise ValueError("Use a track file and positive repeat and thread counts")
    units = Units(args.pixel_pitch_um, args.slice_spacing_um, args.fps, args.image_size_px)
    calibration = DepthCalibration(args.measurement_first_plane_um, args.event_origin_um)
    calibration.offset_um(units)
    digest = sha256(args.tracks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    trials = []
    for index in range(args.repeats + 1):
        order = ("staged", "combined") if index % 2 else ("combined", "staged")
        row = {}
        for method in order:
            with TemporaryDirectory(dir=args.output.parent, prefix="ra3d-bench-") as folder:
                checks, row[method] = _measure(args, Path(folder), method == "staged")
            if digest != checks["input_sha256"] or digest != checks["trajectory_input_sha256"]:
                raise ValueError("Raw input changed during timing")
            if reference is None:
                reference = checks
            if reference != checks:
                raise ValueError("Different model, event count or prediction bytes across CLI runs")
        if index:
            trials.append(row)
    if sha256(args.tracks) != digest:
        raise ValueError("Raw input changed during timing")
    medians = {
        key: {name: median(row[key][name] for row in trials) for name in ("seconds", "output_bytes")}
        for key in ("staged", "combined")
    }
    report = dict(
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            pyarrow=pyarrow.__version__,
        ),
        scene_id=args.scene_id,
        units=vars(units),
        calibration=vars(calibration),
        selection=args.selection,
        keep_alternatives=args.keep_alternatives,
        tree_device=args.tree_device,
        cpu_threads=args.cpu_threads,
        checks=reference,
        warmup_pairs=1,
        trials=trials,
        medians=medians,
    )
    write_json(report, args.output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True, help="One unsmoothed track file")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--measurement-first-plane-um", type=float, required=True)
    parser.add_argument("--event-origin-um", type=float, required=True)
    parser.add_argument("--pixel-pitch-um", type=float, default=10)
    parser.add_argument("--slice-spacing-um", type=float, default=100)
    parser.add_argument("--fps", type=float, default=4000)
    parser.add_argument("--image-size-px", type=int, default=1024)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--tree-device", default="cpu")
    parser.add_argument("--selection", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--keep-alternatives", action="store_true")
    parser.add_argument("--repeats", type=int, default=4)
    result = benchmark(parser.parse_args())
    print(json.dumps(result["medians"]))


if __name__ == "__main__":
    main()
