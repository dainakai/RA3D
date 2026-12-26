"""Measure localization errors and identity retention on one labeled recording."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from audit_tracking import assign, association, errors
from ra3d.io import (
    read_table,
    require_columns,
    require_integer,
    require_unique,
    sha256,
    write_json,
    write_table,
)
from ra3d.tracks import checked_link, read_tracks


def check_recording(table, scene, start, stop, name):
    require_integer(table, ["frame"], name=name)
    if table.empty or not table.frame.between(start, stop - 1).all():
        raise ValueError(f"Expected nonempty {name} within the recording")
    for key in ("scene_id", "synth_seed"):
        if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
            raise ValueError(f"Wrong scene in {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tracks", type=Path, help="Raw linked observation file")
    source.add_argument("--link-run", type=Path, help="Read the checked table and its calibration together")
    parser.add_argument("--particles", type=Path, required=True, help="One truth row per particle and frame")
    parser.add_argument(
        "--truth-xy-um", action="store_true", help="Use truth x_um and y_um instead of x_px and y_px"
    )
    parser.add_argument("--truth-id", choices=("particle_id", "track_id"), default="particle_id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--particles-per-frame", type=int, help="Check a known constant in-volume count")
    parser.add_argument("--volume-front-um", type=float, required=True, help="Optical depth at truth z_um=0")
    parser.add_argument("--measurement-first-plane-um", type=float, help="Depth at z=1")
    parser.add_argument("--pixel-pitch-um", type=float)
    parser.add_argument("--slice-spacing-um", type=float)
    radius = parser.add_mutually_exclusive_group()
    radius.add_argument(
        "--xy-gate-px", type=float, default=8.0, help="Matching radius in table pixels (default 8)"
    )
    radius.add_argument(
        "--xy-gate-um", type=float, help="Use a common physical matching radius across instruments"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    if args.link_run is not None:
        args.tracks, geometry, receipt = checked_link(args.link_run)
        for key, value in geometry.items():
            if getattr(args, key) not in (None, value):
                raise ValueError(f"{key} conflicts with the link directory")
            setattr(args, key, value)
    start, stop = args.first_frame, args.first_frame + args.frames
    pitch, dz, gate = args.pixel_pitch_um, args.slice_spacing_um, args.xy_gate_px
    front, first = args.volume_front_um, args.measurement_first_plane_um
    if None in (pitch, dz, first):
        raise ValueError("Supply the pixel pitch, slice spacing and measurement first plane")
    if args.xy_gate_um is not None and pitch > 0:
        gate = args.xy_gate_um / pitch
    if not np.isfinite([front, first, pitch, dz, gate]).all() or min(pitch, dz, gate) <= 0:
        raise ValueError("Invalid optical calibration or XY gate")
    count = args.particles_per_frame
    if args.frames < 1 or (count is not None and count < 1):
        raise ValueError("Expected positive frame and particle counts")
    if not args.tracks.is_file() or not args.particles.is_file():
        raise ValueError("Supply a linked track file and a particle truth file")
    truth = read_table(args.particles)
    check_recording(truth, args.scene_id, start, stop, "particles")
    if "center_in_volume" in truth:
        if not truth.center_in_volume.isin([0, 1]).all():
            raise ValueError("Expected binary center_in_volume flags")
        truth = truth.loc[truth.center_in_volume.eq(1)]
    if args.truth_xy_um:
        require_columns(truth, ["x_um", "y_um"], name="particles", finite=True)
        truth = truth.assign(x_px=truth.x_um / pitch, y_px=truth.y_um / pitch)
    require_integer(truth, [args.truth_id], name="particles")
    if args.truth_id != "particle_id":
        truth = truth.assign(particle_id=truth[args.truth_id])
    require_unique(truth, ["frame", "particle_id"], name="particles")
    require_columns(truth, ["x_px", "y_px", "z_um", "diameter_um"], name="particles", finite=True)
    if truth.empty or (truth.diameter_um <= 0).any():
        raise ValueError("Expected in-volume truth with positive diameters")
    if count is not None and (
        len(truth) != args.frames * count or not truth.groupby("frame").size().eq(count).all()
    ):
        raise ValueError("Wrong number of in-volume particles per frame")
    truth = truth.sort_values(["frame", "particle_id"]).reset_index(drop=True)
    rows = read_tracks(args.tracks)
    check_recording(rows, args.scene_id, start, stop, "tracks")
    rows = rows.sort_values(["frame", "x", "y", "z", "diameter_px"], kind="stable").reset_index(drop=True)
    rows["depth_um"] = first + (rows.z - 1) * dz
    rows["diam_um"] = rows.diameter_px * pitch
    match, reverse = assign(truth, rows, start, stop, gate)
    hit = match >= 0
    mapped = rows.loc[reverse >= 0, ["frame", "track_id"]].rename(columns={"track_id": "observed_track_id"})
    mapped["source_particle_id"] = truth.particle_id.to_numpy()[reverse[reverse >= 0]]
    result = dict(
        scene_id=args.scene_id,
        first_frame=start,
        frames=args.frames,
        xy_gate_px=gate,
        xy_gate_um=gate * pitch,
        truth_xy="micrometres" if args.truth_xy_um else "pixels",
        truth_id=args.truth_id,
        volume_front_um=front,
        measurement_first_plane_um=first,
        pixel_pitch_um=pitch,
        slice_spacing_um=dz,
        particles_sha256=sha256(args.particles),
        tracks_sha256=sha256(args.tracks),
        truth_observations=len(truth),
        detections=len(rows),
        matched=len(mapped),
        coverage=len(mapped) / len(truth),
        in_volume_precision=len(mapped) / len(rows),
        all_matched=errors(truth, rows, match, hit, front),
        endpoint_pairs={lag: association(truth, rows, match, reverse, hit, lag) for lag in (1, 10, 30, 100)},
    )
    if args.link_run is not None:
        if receipt["trajectory_sha256"] != result["tracks_sha256"]:
            raise ValueError("Linked table changed during the audit")
        metadata = receipt.get("normalization", receipt)
        result["association_unit_um"] = metadata.get("association_unit_um")
        result["measurement_grid"] = metadata.get("measurement_grid")
    args.output.mkdir(parents=True, exist_ok=False)
    path = write_table(mapped.reset_index(drop=True), args.output / "mapping.parquet")
    result["mapping_sha256"] = sha256(path)
    write_json(result, args.output / "tracking.json")
    print(f"Matched {len(mapped)} of {len(truth)} particle observations in {args.frames} frames")


if __name__ == "__main__":
    main()
