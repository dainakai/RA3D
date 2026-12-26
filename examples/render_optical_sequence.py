"""Render two synchronized holograms per frame from physical particles and write a HoloD3 acquisition."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from ra3d.io import require_columns, require_integer, sha256, write_json
from ra3d.simulation.render import HologramSimulator, RenderOptions


def acquisition(options, *, start, spacing, planes, stride, separation):
    if start is None:
        start = options.primary_front_um
    scalars = (options.pixel_pitch_um, options.wavelength_um, options.primary_front_um, separation, spacing)
    if not all(math.isfinite(v) and v > 0 for v in scalars) or not math.isfinite(start):
        raise ValueError("Supply positive physical scales and a finite first reconstruction plane")
    if options.image_size_px <= 0 or planes < 2 or stride < 1:
        raise ValueError("Expected a positive image size and stride and at least two planes")
    if options.propagation_size_px % 2 or options.image_size_px % 2:
        raise ValueError("Use even square dimensions for the simulator's centered frequency grid")
    if options.wavelength_um >= math.sqrt(2) * options.pixel_pitch_um:
        raise ValueError(
            "This propagator requires real spatial frequencies. Check wavelength and pitch units."
        )
    return {
        "schema_version": 1,
        "name": "ra3d-synthetic-pair",
        "description": "Synchronized synthetic holograms with the same registered field on both cameras.",
        "mode": "dual_phase_retrieval",
        "frames": {"primary_holograms": "primary", "secondary_holograms": "secondary"},
        "optics": {
            "wavelength_um": options.wavelength_um,
            "pixel_pitch_um": options.pixel_pitch_um,
            "image_size_px": options.image_size_px,
            "phase_retrieval_distance_um": separation,
            "reconstruction_start_um": start,
            "slice_spacing_um": spacing,
            "slice_count": planes,
        },
        "reconstruction": {
            "phase_retrieval_iterations": 3,
            "fft_padding_side": options.propagation_size_px,
            "minip_slice_step": stride,
        },
    }


def positions(path, pitch, front, end_frame):
    columns = ["frame", "x_um", "y_um", "z_um", "diameter_um"]
    if path.suffix == ".parquet":
        filters = None if end_frame is None else [("frame", "<", end_frame)]
        rows = pd.read_parquet(path, columns=columns, filters=filters)
    else:
        rows = pd.read_csv(path, usecols=columns, float_precision="round_trip")
        if end_frame is not None:
            rows = rows[rows.frame < end_frame].copy()
    require_integer(rows, ["frame"])
    require_columns(rows, columns[1:], finite=True)
    if rows.empty or (rows.diameter_um <= 0).any() or (rows.z_um < -front).any():
        raise ValueError("Supply nonempty particle layers with positive diameter in front of the camera")
    count = rows.frame.nunique()
    if (
        rows.frame.min() != 0
        or rows.frame.max() != count - 1
        or (end_frame is not None and count != end_frame)
    ):
        raise ValueError("Supply all frames from zero up to the exclusive end, without gaps")
    # Pre-existing pixel columns belong to the previous camera. Retain off-axis
    # particles because their diffracted fields can still reach the active area.
    return rows.assign(x_px=rows.x_um / pitch, y_px=rows.y_um / pitch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--particles", required=True, type=Path, help="Physical CSV or Parquet, Z from volume front"
    )
    parser.add_argument("--output", required=True, type=Path, help="A new directory for images and metadata")
    parser.add_argument("--end-frame", type=int, help="Exclusive. Frame numbering begins at zero.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pixel-pitch-um", type=float, default=10.0)
    parser.add_argument("--wavelength-um", type=float, default=0.6328)
    parser.add_argument("--image-size-px", type=int, default=1024)
    parser.add_argument("--fft-padding-side", type=int, default=1536)
    parser.add_argument("--volume-front-um", type=float, default=74900.0)
    parser.add_argument("--camera-separation-um", type=float, default=21450.0)
    parser.add_argument("--reconstruction-start-um", type=float, help="Defaults to the volume front")
    parser.add_argument("--slice-count", type=int, default=1024)
    parser.add_argument("--slice-spacing-um", type=float, default=100.0)
    parser.add_argument("--minip-slice-step", type=int, default=2)
    args = parser.parse_args(argv)
    root = args.output
    if root.exists():
        raise FileExistsError(f"Choose a new output directory for each optical setup: {root}")
    options = RenderOptions(
        image_size_px=args.image_size_px,
        propagation_size_px=args.fft_padding_side,
        pixel_pitch_um=args.pixel_pitch_um,
        wavelength_um=args.wavelength_um,
        primary_front_um=args.volume_front_um,
        secondary_front_um=args.volume_front_um + args.camera_separation_um,
    )
    config = acquisition(
        options,
        start=args.reconstruction_start_um,
        spacing=args.slice_spacing_um,
        planes=args.slice_count,
        stride=args.minip_slice_step,
        separation=args.camera_separation_um,
    )
    digest = sha256(args.particles)
    rows = positions(args.particles, args.pixel_pitch_um, args.volume_front_um, args.end_frame)
    if sha256(args.particles) != digest:
        raise ValueError("Particle table changed while reading")
    engine = HologramSimulator(options, device=args.device)
    roles = ("primary", "secondary")
    root.mkdir(parents=True)
    for role in roles:
        (root / role).mkdir()
    checksums = {}
    for frame, layer in rows.groupby("frame", sort=True):
        for role, image in zip(roles, engine.render(layer), strict=True):
            if not np.isfinite(image).all():
                raise ValueError(f"Nonfinite intensity at frame {frame}")
            key = f"{role}/{int(frame) + 1:06d}.png"
            Image.fromarray(np.rint(image).astype(np.uint8)).save(root / key)
            checksums[key] = sha256(root / key)
        if frame == 0 or (frame + 1) % 64 == 0:
            print(f"Frame pairs rendered: {int(frame) + 1}", flush=True)
    write_json(checksums, root / "images-sha256.json")
    settings = root / "holod3.yaml"
    settings.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(
        dict(
            options=asdict(options),
            device=str(engine.device),
            frames=len(checksums) // 2,
            particle_rows=len(rows),
            particles_sha256=digest,
            field_width_um=options.image_size_px * options.pixel_pitch_um,
            padded_width_um=options.propagation_size_px * options.pixel_pitch_um,
            event_origin_um=options.primary_front_um,
            acquisition_sha256=sha256(settings),
            manifest_sha256=sha256(root / "images-sha256.json"),
        ),
        root / "render.json",
    )
    print(f"Total frame pairs: {len(checksums) // 2}. Use --acquisition {settings}")


if __name__ == "__main__":
    main()
