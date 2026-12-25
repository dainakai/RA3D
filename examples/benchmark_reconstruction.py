r"""Compare CPU hologram reconstruction on the small RA3D demo.

    python examples/benchmark_reconstruction.py --acquisition data/demo/acquisition.yaml \
        --frames 5253 5254 5261 5262 --depths 1 127.125 381.07 899.875

Run the same script with PYTHONPATH pointing at each checkout's src directory.
The first frame warms the FFT libraries. Remaining frames are timed separately.
Each frame FFT includes image loading, calibration, phase retrieval and padding.
Each depth reuses that FFT. The SHA-256 digest covers all complex spectra, all
intensity pixels and the means used for boundary crops, including the warm-up.
"""

import argparse
import hashlib
import json
import statistics
from time import perf_counter

import numpy as np
import torch

from ra3d.acquisition import Acquisition, Reconstructor


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--acquisition", required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[5253, 5254, 5261, 5262])
    parser.add_argument("--depths", type=float, nargs="+", default=[1, 127.125, 381.07, 899.875])
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--expect-sha256")
    args = parser.parse_args()
    if len(args.frames) < 2 or len(set(args.frames)) != len(args.frames):
        parser.error("Select at least two distinct frames")
    if args.cpu_threads < 1 or not np.isfinite(args.depths).all():
        parser.error("Use a positive thread count and finite depths")
    torch.set_num_threads(args.cpu_threads)
    acquisition = Acquisition.load(args.acquisition)
    digest = hashlib.sha256()
    start = perf_counter()
    engine = Reconstructor(acquisition, device="cpu")
    setup = perf_counter() - start
    runs = []
    for frame in args.frames:
        start = perf_counter()
        spectrum = engine.frame_fft(frame)
        fft_seconds = perf_counter() - start
        digest.update(spectrum.numpy().tobytes())
        depth_seconds = []
        for z in args.depths:
            start = perf_counter()
            image = engine.intensity(frame, z)
            depth_seconds.append(perf_counter() - start)
            digest.update(image.tobytes())
            digest.update(image.mean().tobytes())
        runs.append({"frame": frame, "fft_seconds": fft_seconds, "depth_seconds": depth_seconds})
    if args.expect_sha256 is not None and digest.hexdigest() != args.expect_sha256:
        raise ValueError(f"Reconstruction digest mismatch. Observed {digest.hexdigest()}")
    measured = runs[1:]
    summary = {
        "cpu_threads": args.cpu_threads,
        "depth_slices": args.depths,
        "sha256": digest.hexdigest(),
        "setup_seconds": setup,
        "warmup": runs[0],
        "median_frame_fft_seconds": statistics.median(row["fft_seconds"] for row in measured),
        "median_depth_seconds": statistics.median(t for row in measured for t in row["depth_seconds"]),
        "median_frame_total_seconds": statistics.median(
            row["fft_seconds"] + sum(row["depth_seconds"]) for row in measured
        ),
        "runs": measured,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
