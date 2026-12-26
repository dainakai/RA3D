"""Compare image crops or prefetching on identical image requests and trajectories."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ra3d.acquisition import Acquisition, Reconstructor
from ra3d.config import IMAGE_FEATURES, KEY_COLUMNS
from ra3d.features import image_features
from ra3d.io import read_table, sha256, write_json
from ra3d.tracks import read_tracks


class Profile(Reconstructor):
    """Count the number of pixels returned by each reconstruction path."""

    def __init__(self, acquisition, device, dense, *, prefetch=False):
        super().__init__(acquisition, device, prefetch=prefetch)
        self.full_planes = 0
        self.cropped_planes = 0
        self.patches = 0
        if dense:
            self.interior_crops = None

    def intensity(self, frame, z_slice):
        self.full_planes += 1
        return super().intensity(frame, z_slice)

    def interior_crops(self, frame, z_slice, centers, size):
        crops = super().interior_crops(frame, z_slice, centers, size)
        if crops is not None:
            self.cropped_planes += 1
            self.patches += len(crops)
        return crops

    def counts(self):
        return dict(
            full_planes=self.full_planes,
            cropped_planes=self.cropped_planes,
            patches=self.patches,
            returned_float32_pixels=self.full_planes * self.acquisition.units.image_size_px**2
            + self.patches * 128**2,
        )


def benchmark(
    run,
    acquisition,
    output,
    first_frame,
    frames,
    device,
    cpu_threads,
    repeats,
    check_saved,
    compare_prefetch=False,
):
    if output.exists():
        raise FileExistsError("Choose a fresh output file")
    if frames < 1 or cpu_threads < 1 or repeats < 1:
        raise ValueError("Choose positive frame, thread and repeat counts")
    source = run / "image_features.parquet"
    observations = run / "tracks.parquet"
    acq = Acquisition.load(acquisition)
    data = read_table(source)
    rows = data.loc[data.candidate_frame.between(first_frame, first_frame + frames - 1)].reset_index(
        drop=True
    )
    if rows.empty:
        raise ValueError("No selected candidates in the requested interval")
    tracks = read_tracks(observations)
    ids = set(rows.vanished_track_id) | set(rows.survivor_track_id)
    tracks = tracks[tracks.track_id.isin(ids)].reset_index(drop=True)
    gpu = torch.device(device).type == "cuda"

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    torch.set_num_threads(cpu_threads)
    columns = KEY_COLUMNS + IMAGE_FEATURES
    reference = rows[columns] if check_saved else None
    names = ("serial", "prefetch") if compare_prefetch else ("dense", "crops")
    results = {name: {} for name in names}
    with threadpool_limits(limits=cpu_threads):
        for i in range(repeats + 1):
            for name in names if i % 2 else reversed(names):
                engine = Profile(acq, device, name == "dense", prefetch=name == "prefetch")
                gc.collect()
                sync()
                start = perf_counter()
                actual = image_features(rows, tracks, engine)[columns]
                sync()
                elapsed = perf_counter() - start
                if reference is None:
                    reference = actual
                else:
                    pd.testing.assert_frame_equal(reference, actual, check_exact=True)
                entry = results[name]
                if i == 0:
                    entry.update(warmup_seconds=elapsed, counts=engine.counts(), seconds=[])
                else:
                    if entry["counts"] != engine.counts():
                        raise ValueError("Inconsistent image requests between repetitions")
                    entry["seconds"].append(elapsed)
                print(name, i if i else "warmup", f"{elapsed:.3f} s", flush=True)
                del engine
    for entry in results.values():
        entry["median_seconds"] = median(entry["seconds"])
    earlier, later = (results[key] for key in names)
    a, b = earlier["counts"], later["counts"]
    if compare_prefetch and a != b:
        raise ValueError("Prefetch changed the requested crops")
    if a["full_planes"] + a["cropped_planes"] != b["full_planes"] + b["cropped_planes"]:
        raise ValueError("Different numbers of reconstructed planes")
    report = dict(
        first_frame=first_frame,
        frames=frames,
        candidates=len(rows),
        participating_tracks=len(ids),
        rendered=int(reference.rendered_pre_frames.sum()),
        skipped=int(reference.skipped_pre_frames.sum()),
        compared_columns=columns,
        checked_saved_features=check_saved,
        device=device,
        gpu=torch.cuda.get_device_name(device) if gpu else None,
        cpu_threads=cpu_threads,
        versions=dict(numpy=np.__version__, pandas=pd.__version__, torch=str(torch.__version__)),
        features_sha256=sha256(source),
        tracks_sha256=sha256(observations),
        acquisition_sha256=sha256(acquisition),
        results=results,
        speedup=earlier["median_seconds"] / later["median_seconds"],
    )
    write_json(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "acquisition", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--first-frame", type=int, required=True)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--compare-prefetch", action="store_true", help="Use crops for both runs and toggle image prefetch"
    )
    parser.add_argument(
        "--check-saved", action="store_true", help="Also require exact agreement with the input measurements"
    )
    result = benchmark(**vars(parser.parse_args()))
    print("Median image feature time ratio", " / ".join(result["results"]), result["speedup"])


if __name__ == "__main__":
    main()
