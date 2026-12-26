"""Check the coverage, units and consecutive steps in one linked recording before inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import require_integer, sha256
from ra3d.tracks import read_tracks
from ra3d.triplets import LAGS


def distribution(values):
    """Report the observed range and quantiles, with no estimate for an empty set."""
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("Converted measurements must be finite. Check the units and input values.")
    low, median, p95, p99, high = np.quantile(values, [0, 0.5, 0.95, 0.99, 1])
    return dict(min=float(low), median=float(median), p95=float(p95), p99=float(p99), max=float(high))


def recording_id(table):
    scene = None
    for key in ("scene_id", "synth_seed"):
        if key in table:
            require_integer(table, [key], name="tracks")
            value = int(table[key].iloc[0])
            if not table[key].eq(value).all() or (scene is not None and value != scene):
                raise ValueError("Expected one recording with consistent scene_id and synth_seed values")
            scene = value
    return scene


def inspect_tracks(source, units, calibration):
    path = Path(source)
    if not path.is_file():
        raise ValueError("Supply one linked trajectory file in CSV, CSV.gz or Parquet format")
    tracks = read_tracks(path)
    scene = recording_id(tracks)
    # Keep keys separate from floating-point coordinates, including IDs above 2**53.
    ids = tracks.track_id.to_numpy()
    first, last = int(tracks.frame.min()), int(tracks.frame.max())
    if not np.iinfo(np.int64).min <= first <= last <= np.iinfo(np.int64).max:
        raise ValueError("Frame numbers must fit in signed 64-bit integers")
    frames = tracks.frame.to_numpy(np.int64)
    populated = int(tracks.frame.nunique())
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(ids)])
    diameter = tracks.diameter_px.to_numpy(float) * units.pixel_pitch_um
    z = tracks.z.to_numpy(float)
    depth = z * units.slice_spacing_um + calibration.offset_um(units)
    # Within a sorted track, the endpoint difference equals the row distance only
    # when every intermediate frame is present. Never allocate by recording span.
    unsigned = frames.view(np.uint64)

    def uninterrupted(lag):
        return (ids[lag:] == ids[:-lag]) & (unsigned[lag:] - unsigned[:-lag] == lag)

    lookahead = {}
    for lag in LAGS:
        dense = uninterrupted(lag)
        change = np.abs(diameter[lag:] - diameter[:-lag])
        lookahead[str(lag)] = dict(
            uninterrupted=int(dense.sum()),
            changes_over_5_um=int((dense & (change > 5)).sum()),
        )
    left = np.flatnonzero(uninterrupted(1))
    right = left + 1
    delta = np.abs(diameter[right] - diameter[left])
    x = tracks.x.to_numpy(float)
    y = tracks.y.to_numpy(float)
    xy_step = np.hypot(x[right] - x[left], y[right] - y[left]) * units.pixel_pitch_um
    z_step = np.abs(z[right] - z[left]) * units.slice_spacing_um
    relative = 100 * delta / (0.5 * diameter[left] + 0.5 * diameter[right])

    def step_summary(values):
        if not len(values):
            return None
        row = left[values.argmax()]
        return dict(**distribution(values), max_at=dict(track_id=int(ids[row]), from_frame=int(frames[row])))

    return dict(
        sha256=sha256(path),
        scene_id=scene,
        units=vars(units),
        calibration=vars(calibration),
        observations=len(tracks),
        frames=dict(
            first=first,
            last=last,
            populated=populated,
            empty_in_span=last - first + 1 - populated,
            elapsed_seconds=(last - first) / units.fps,
        ),
        tracks=dict(
            count=len(starts),
            singletons=int((lengths == 1).sum()),
            observations_per_track=distribution(lengths),
            gap_intervals=len(tracks) - len(starts) - len(left),
        ),
        measurements=dict(
            diameter_um=distribution(diameter),
            diameter_at_least_20_um=int((diameter >= 20).sum()),
            depth_um=distribution(depth),
            x_px=distribution(x),
            y_px=distribution(y),
        ),
        adjacent_pairs=dict(
            count=len(left),
            xy_step_um=step_summary(xy_step),
            absolute_z_step_um=step_summary(z_step),
            absolute_diameter_step_um=step_summary(delta),
            relative_diameter_step_percent=step_summary(relative),
        ),
        diameter_by_lag=lookahead,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True, help="One raw CSV, CSV.gz or Parquet file")
    parser.add_argument("--measurement-first-plane-um", type=float, required=True)
    parser.add_argument("--event-origin-um", type=float, required=True)
    parser.add_argument("--pixel-pitch-um", type=float, required=True)
    parser.add_argument("--slice-spacing-um", type=float, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--image-size-px", type=int, default=1024)
    parser.add_argument(
        "--output", type=Path, help="Also write a new JSON file without replacing an existing file"
    )
    args = parser.parse_args(argv)
    try:
        calibration = DepthCalibration(args.measurement_first_plane_um, args.event_origin_um)
        units = Units(args.pixel_pitch_um, args.slice_spacing_um, args.fps, args.image_size_px)
        text = json.dumps(inspect_tracks(args.tracks, units, calibration), indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
