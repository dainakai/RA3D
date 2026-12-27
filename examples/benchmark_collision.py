r"""Time collision scoring on one in-memory 92-feature scene.

Run from an installed checkout with the published model and development features:

    python examples/benchmark_collision.py --model data/models/paper \
        --features data/features/train/seed260740/paper92.parquet --cpu-threads 1 --repeats 3

Use the same script, inputs, thread limits and machine for both revisions. Set
PYTHONPATH=/path/to/other/checkout/src to benchmark that checkout. Compare
event_sha256 before interpreting timings. For a stricter check pass the digest
of the reference run with --expect-sha256. The digest covers event order,
identity, time, position and scores. Changing the CPU thread count can change
floating-point scores even at a fixed revision. Timings exclude I/O, model loading,
measurement, linking, candidate generation, feature extraction and hashing.
build_set_arrays is included in relation_scores. All steps are in predict_full.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
import torch

from ra3d import cascade
from ra3d._core import relation
from ra3d.io import read_table
from ra3d.models import load_model


def event_digest(predictions: pd.DataFrame) -> str:
    digest = sha256()
    for name in (
        "synth_seed",
        "vanished_track_id",
        "survivor_track_id",
        "candidate_frame_raw",
        "candidate_frame",
    ):
        digest.update(predictions[name].to_numpy(dtype="<i8").tobytes())
    for name in ("x_um", "y_um", "z_um", "base_score", "score"):
        digest.update(predictions[name].to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


def timed(function, times):
    def measure(*args, **kwargs):
        start = perf_counter()
        result = function(*args, **kwargs)
        times[function.__name__] = perf_counter() - start
        return result

    return measure


def benchmark(frame, bundle, scene_id, repeats, expected, tree_device="cpu"):
    # Time the production call, including input checks and output assembly.
    options = {}
    if tree_device != "cpu":
        from ra3d.tree_acceleration import tree_accelerator

        options["accelerator"] = tree_accelerator(tree_device)
    records = []
    times = {}
    with ExitStack() as stack:
        for module, names in [
            (
                cascade,
                [
                    "ensemble_scores",
                    "context_frame",
                    "temporal_mode_predictions",
                    "correct_predictions",
                ],
            ),
            # v0.1 imported the scorer at module load. Newer releases defer the
            # PyTorch import until the image pipeline actually needs attention.
            (cascade if hasattr(cascade, "relation_scores") else relation, ["relation_scores"]),
            (relation, ["build_set_arrays"]),
        ]:
            for name in names:
                stack.enter_context(patch.object(module, name, timed(getattr(module, name), times)))
        for iteration in range(repeats + 1):
            times.clear()
            predictions, audit = timed(cascade.predict_full, times)(
                frame, bundle, scene_id=scene_id, **options
            )
            digest = event_digest(predictions)
            if expected is not None and digest != expected:
                raise ValueError(f"Event digest {digest} differs from expected {expected}")
            expected = digest
            if iteration:
                records.append(times.copy())
    return {
        "scene_id": scene_id,
        "candidates": len(frame),
        "sets": audit["relation"]["output_sets"],
        "events": len(predictions),
        "event_sha256": digest,
        "warmups": 1,
        "tree_device": tree_device,
        "accelerated_calls_including_warmup": options["accelerator"].calls if options else [],
        "median_seconds": {key: statistics.median(row[key] for row in records) for key in records[0]},
        "runs_seconds": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--tree-device", default="cpu")
    args = parser.parse_args()
    if args.repeats < 1 or args.cpu_threads < 1:
        parser.error("--repeats and --cpu-threads must be positive")
    frame = read_table(args.features)
    if frame.empty or ("synth_seed" in frame and frame["synth_seed"].nunique(dropna=False) != 1):
        parser.error("Supply a nonempty candidate table for a single scene")
    scene_id = int(frame["synth_seed"].iloc[0]) if "synth_seed" in frame else 0
    bundle = load_model(args.model, device="cpu")
    torch.set_num_threads(args.cpu_threads)
    with threadpool_limits(limits=args.cpu_threads):
        report = benchmark(frame, bundle, scene_id, args.repeats, args.expect_sha256, args.tree_device)
    report["cpu_threads"] = args.cpu_threads
    report["versions"] = {module.__name__: module.__version__ for module in (np, pd, torch, sklearn)}
    if args.tree_device.startswith("cuda"):
        import triton

        report["versions"]["triton"] = triton.__version__
        report["gpu"] = torch.cuda.get_device_name(args.tree_device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
