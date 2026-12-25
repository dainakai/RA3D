"""Time automatic smoothing on a loaded trajectory file and check every fit against NumPy."""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from ra3d.io import sha256, write_json
from ra3d.smoothing import smooth_tracks
from ra3d.tracks import read_tracks


def _settings(audit):
    """Compare the fit and the whole grid, excluding backend names and elapsed times."""
    tuning = audit["tuning"].copy()
    tuning["candidates"] = [row.copy() for row in tuning["candidates"]]
    tuning["selected"] = tuning["selected"].copy()
    for row in [tuning["selected"], *tuning["candidates"]]:
        row.pop("seconds")
    return dict(options=audit["options"], fit=audit["fit"], tuning=tuning)


def _digest(table):
    digest = hashlib.sha256()
    for key in ("track_id", "frame", "x", "y", "z", "vx", "vy", "vz", "postOutProb"):
        dtype = "<i8" if key in ("track_id", "frame") else "<f8"
        digest.update(table[key].to_numpy(dtype=dtype).tobytes())
    return digest.hexdigest()


def benchmark(*, tracks, output, backend, cpu_threads, repeats):
    if cpu_threads < 1 or repeats < 1:
        raise ValueError("Use positive CPU thread and repeat counts")
    if output.exists():
        raise FileExistsError(f"Choose a fresh report path: {output}")
    digest = sha256(tracks)
    raw = read_tracks(tracks)
    # With no execution options this also runs against the original v0.1.1 source tree.
    kwargs = {} if (backend, cpu_threads) == ("numpy", 1) else dict(backend=backend, cpu_threads=cpu_threads)
    reference, audit = smooth_tracks(raw)
    settings = _settings(audit)
    seconds = []
    for rep in range(repeats + 1):
        gc.collect()
        start = perf_counter()
        result, report = smooth_tracks(raw, **kwargs)
        elapsed = perf_counter() - start
        pd.testing.assert_frame_equal(reference, result, check_exact=True)
        if _settings(report) != settings:
            raise ValueError(
                "Smoothing settings, trial results or final fit differ from the serial reference"
            )
        del result
        if rep:
            seconds.append(elapsed)
    if sha256(tracks) != digest:
        raise ValueError("Input changed during timing")
    summary = dict(
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        input_sha256=digest,
        smoothed_values_sha256=_digest(reference),
        observations=len(raw),
        tracks=int(raw.track_id.nunique()),
        backend=backend,
        cpu_threads=cpu_threads,
        wall_seconds=seconds,
        median_seconds=median(seconds),
        **settings,
    )
    write_json(summary, output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=["numpy", "native"], default="numpy")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    result = benchmark(**vars(parser.parse_args()))
    print(
        f"Median {result['median_seconds']:.3f} s, smoothed values SHA-256 {result['smoothed_values_sha256']}"
    )
