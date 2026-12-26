"""RA3D adapters for HoloD3 particle measurements and HoloD3-Linker trajectories."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from .io import read_table, require_columns, require_integer, write_table, write_json, sha256
from .config import Units
from .tracks import measurement_grid, optical_number, read_linker_tracks

HOLOD3_COMMIT = "06da6e5b8734916fa1de33aa7973030c49e1679a"
LINKER_COMMIT = "633c18204ffd41b368379568072a0c4f363a791f"


def detect(
    acquisition,
    output,
    *,
    holod3_root,
    holod3_python=None,
    phase_overlap=None,
    phase_overlap_scaled=False,
    detector="yolo",
    device="cpu",
    weights=None,
    limit=0,
    dry_run=False,
    cpu_threads=None,
):
    """Run HoloD3, optionally in its own environment. None selects its acquisition-aware policy."""
    root = Path(holod3_root).expanduser().resolve()
    if not (root / "holod3/cli.py").is_file():
        raise ValueError(
            "holod3_root must point to an installed HoloD3 source checkout; see docs/upstream.md"
        )
    if detector not in {"yolo", "center", "rfdetr"}:
        raise ValueError(f"Unknown HoloD3 detector: {detector}")
    if phase_overlap_scaled and phase_overlap is not None:
        raise ValueError("Choose only one phase-overlap policy")
    weights = weights or {}
    if "yolo" in weights and ("detector" in weights or detector != "yolo"):
        raise ValueError("--yolo-weights requires YOLO and cannot be combined with --detector-weights")
    reconstruction_weights = {"depth-primary", "depth-fallback", "diameter"}
    if reconstruction_weights.intersection(weights):
        if phase_overlap or phase_overlap_scaled:
            raise ValueError("Phase overlap requires its own depth and diameter models")
        phase_overlap = False
    # Keep the venv symlink. Resolving it would run the base interpreter instead.
    python = str(Path(holod3_python).expanduser().absolute()) if holod3_python else sys.executable
    command = [
        python,
        "-m",
        "holod3.cli",
        "infer",
        "--acquisition",
        str(Path(acquisition).expanduser().resolve()),
        "--run-dir",
        str(Path(output).expanduser().resolve()),
        "--device",
        device,
        "--yolo-device",
        device.removeprefix("cuda:") if detector == "yolo" else device,
        "--limit",
        str(limit),
        "--no-visualization",
    ]
    if detector != "yolo":
        command.extend(["--detector", detector])
    if phase_overlap_scaled:
        # Match the estimator and projection method across different sensor grids.
        command.extend(["--preset", "phase-overlap-scaled"])
    elif phase_overlap is False:
        # Also accepted by the original paper checkout, before phase overlap existed.
        command.extend(["--preset", "portable-torch"])
    elif phase_overlap:
        command.append("--phase-overlap")
    else:
        # HoloD3 infer's automatic fallback otherwise requires TensorRT.
        command.extend(["--depth-backend", "torch", "--diameter-backend", "torch", "--no-depth-cuda-graphs"])
    for role, path in weights.items():
        if role not in {"yolo", "detector", *reconstruction_weights}:
            raise ValueError(f"Unknown HoloD3 model role: {role}")
        command.extend(["--" + role + "-weights", str(Path(path).expanduser().resolve())])
    if dry_run:
        command.append("--dry-run")
    env = os.environ.copy()
    env["HOLOD3_ROOT"] = str(root)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if cpu_threads is not None:
        env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = str(cpu_threads)
    try:
        subprocess.run(command, cwd=root, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"HoloD3 infer failed (exit {exc.returncode}). See the upstream error above."
        ) from exc


def _link_measurements(rows, estimates, spacing, *, slice_count=None):
    """Adapt one copy of the measurements. Linker reads z_um for cost and slice for export."""
    require_columns(rows, ["slice"], name="particles", finite=True)
    rim = {"rim_z_um", "rim_diameter_um"}
    if estimates == "auto":
        estimates = "rim" if rim.intersection(rows.columns) else "original"
    if estimates == "paper":
        # Released tables can use z_um = slice * dz while current HoloD3
        # references the first plane. Do not reconstruct legacy slices from z_um.
        return "slice"
    if estimates == "rim":
        require_columns(rows, sorted(rim), name="rim measurements", finite=True)
        z = rows.rim_z_um.to_numpy(float)
        diameter = rows.rim_diameter_um.to_numpy(float)
        if (z < 0).any() or (diameter <= 0).any():
            raise ValueError("rim_z_um must be nonnegative and rim_diameter_um must be positive")
        rows["z_um"] = z
        rows["slice"] = 1.0 + z / spacing
        rows["final_diameter_um"] = diameter
        if "rim_depth_um" in rows:
            rows["depth_um"] = rows.rim_depth_um
        depth_source = "rim_z_um"
    elif estimates == "original":
        depth_source = "slice_refined" if "slice_refined" in rows else "slice"
        require_columns(rows, [depth_source], name="particles", finite=True)
        rows["slice"] = rows[depth_source]
        # Without a complete physical Z column Linker assumes a fixed ratio of
        # ten pixels per plane. Use the acquisition's spacing even at other pitches.
        if "z_um" not in rows or not np.isfinite(rows.z_um.to_numpy(float)).all():
            rows["z_um"] = (rows["slice"].to_numpy(float) - 1.0) * spacing
    else:
        raise ValueError(f"Unknown measurement selection: {estimates}")
    if slice_count is not None and (rows["slice"] > slice_count + 1e-6).any():
        raise ValueError("Selected depth exceeds optics.slice_count. Check --slice-spacing-um.")
    # Upstream uses bbox centres for invalid segmentation coordinates during
    # association but writes the unfiltered columns to the individual paths.
    for axis in "xy":
        seg = f"seg_{axis}c"
        if seg in rows:
            rows[seg] = rows[seg].where(np.isfinite(rows[seg]), rows[f"{axis}c"])
    return depth_source


def _check_frames(rows, stats_path, selected_frames):
    """Check a complete run against the detector ledger, including zero-detection frames."""
    stats = read_table(stats_path)
    require_integer(stats, ["frame", "n_detections"], name="frame_stats")
    require_columns(stats, ["file"], name="frame_stats")
    counts = rows.groupby("frame").size()
    if (
        stats.frame.duplicated().any()
        or (selected_frames is not None and len(stats) != selected_frames)
        or not rows.frame.isin(stats.frame).all()
        or not np.array_equal(counts.reindex(stats.frame, fill_value=0), stats.n_detections)
        or not rows.file.eq(rows.frame.map(stats.set_index("frame").file)).all()
    ):
        raise ValueError("Particle rows disagree with HoloD3 frame_stats.csv")
    return int((stats.n_detections == 0).sum())


# Linker writes its input fields to several output tables. Keep association inputs
# and row IDs for joining back to the full measurement ledger. In particular,
# avoid parsing and reserializing repeated checkpoint paths and hashes per particle.
_LINK_COLUMNS = frozenset(
    "frame file row_id raw_row_id raw_det_id class_id conf xc yc w h seg_xc seg_yc x_lap y_lap z_lap "
    "slice slice_refined diameter_px diameter_um final_diameter_um x_um y_um z_um depth_um "
    "rim_z_um rim_depth_um rim_diameter_um rim_applied".split()
)


def _link_table(path, estimates):
    if estimates == "paper":
        return read_table(path)
    if path.suffix == ".csv":
        return pd.read_csv(
            path, usecols=_LINK_COLUMNS.__contains__, low_memory=False, float_precision="round_trip"
        )
    rows = read_table(path)
    return rows.loc[:, rows.columns.isin(_LINK_COLUMNS)].copy()


def link(
    particles,
    output,
    *,
    pixel_pitch_um=None,
    slice_spacing_um=None,
    estimates="auto",
    depth_repair=None,
    frame_offset=0,
    extra_args=(),
    compact=False,
    physical_gates=False,
):
    """Select estimates before linking so association, smoothing and collision features agree."""
    if physical_gates and (not compact or estimates == "paper"):
        raise ValueError("--physical-gates requires --compact and is incompatible with paper linking")
    try:
        from holod3_linker import link_holod3_output
    except ImportError as exc:
        raise RuntimeError('Install the tracking extra: pip install -e ".[tracking]"') from exc
    if estimates == "paper" and depth_repair not in {None, "off"}:
        raise ValueError("Paper linking requires --depth-repair off")
    if depth_repair is None:
        depth_repair = "off" if estimates == "paper" else "split"
    particles = Path(particles).expanduser().resolve()
    path = particles / "particles_3d.csv" if particles.is_dir() else particles
    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Linker output already exists: {output}. Choose an empty directory.")
    summary_path = path.with_name("pipeline_summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if not isinstance(summary, dict) or not isinstance(summary.get("optics", {}), dict):
        raise ValueError("Expected an optics object in pipeline_summary.json")
    optics = summary.get("optics", {})
    grid = measurement_grid(optics)
    first_plane = optics.get("reconstruction_start_um")
    if first_plane is not None:
        first_plane = optical_number(first_plane, "optics.reconstruction_start_um in pipeline_summary.json")
    pitch = pixel_pitch_um if pixel_pitch_um is not None else optics.get("pixel_pitch_um")
    spacing = slice_spacing_um if slice_spacing_um is not None else optics.get("slice_spacing_um", 100.0)
    if physical_gates:
        if pitch is None or (slice_spacing_um is None and "slice_spacing_um" not in optics):
            raise ValueError("--physical-gates needs a recorded or explicit pixel pitch and slice spacing")
        optical_number(pitch, "pixel_pitch_um", positive=True)
        optical_number(spacing, "slice_spacing_um", positive=True)
    units = Units(pixel_pitch_um=float(pitch) if pitch is not None else 10.0, slice_spacing_um=float(spacing))
    rows = _link_table(path, estimates)
    require_integer(rows, ["frame"], name="particles")
    require_columns(rows, ["file"], name="particles")
    if rows.empty or rows.file.isna().any() or (rows.frame < 0).any():
        raise ValueError("Expected nonempty HoloD3 detections with valid filenames and nonnegative frames")
    stats_path = path.with_name("frame_stats.csv")
    empty_frames = None
    if particles.is_dir() and stats_path.is_file():
        empty_frames = _check_frames(rows, stats_path, summary.get("selected_frames"))
    if frame_offset:
        rows["frame"] = rows["frame"] + frame_offset
        require_integer(rows, ["frame"], name="offset particles")
        if (rows.frame < 0).any():
            raise ValueError("The requested frame offset would produce negative frame numbers")
    depth_source = _link_measurements(
        rows, estimates, units.slice_spacing_um, slice_count=optics.get("slice_count")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ra3d-link-input-", dir=output.parent) as temporary:
        source = Path(temporary) / "particles_3d.csv"
        if estimates == "paper":
            # Keep the historical CSV conversion and float parsing exactly.
            if path.suffix == ".csv" and not frame_offset:
                source = path
            else:
                write_table(rows, source)
        else:
            # Current measurement tables include many repeated checkpoint fields.
            # Arrow avoids Python's per-value formatting on this wide intermediate.
            if compact:
                from ._compact_link import ADAPTER_COLUMNS

                rows = rows.loc[:, rows.columns.isin(ADAPTER_COLUMNS)]
            csv.write_csv(pa.Table.from_pandas(rows, preserve_index=False), source)
        del rows
        options = dict(
            output_dir=output,
            pixel_pitch_um=units.pixel_pitch_um if pitch is not None else None,
            depth_repair=depth_repair,
            linker_args=extra_args,
        )
        if compact:
            from ._compact_link import compact_link

            result = compact_link(
                source, Path(temporary), physical_gates=physical_gates, paper=estimates == "paper", **options
            )
            table = read_table(result.trajectory_parquet)
        else:
            result = link_holod3_output(source, **options)
            table = read_linker_tracks(result.tracks_csv)
            write_table(table, output / "trajectory3d.parquet")
    resolved = result.summary()["source"]
    pitch_source = resolved["pixel_pitch_source"]
    if pixel_pitch_um is None and pitch is not None:
        pitch_source = "pipeline_summary.json"
    write_json(
        {
            "source": str(particles),
            "sha256": sha256(path),
            "pipeline_summary_sha256": sha256(summary_path) if summary else None,
            "trajectory_sha256": sha256(output / "trajectory3d.parquet"),
            "pixel_pitch_um": resolved["pixel_pitch_um"],
            "pixel_pitch_source": pitch_source,
            "slice_spacing_um": units.slice_spacing_um,
            **({"measurement_grid": grid} if grid else {}),
            **({"measurement_first_plane_um": first_plane} if first_plane is not None else {}),
            "slice_spacing_source": "command-line"
            if slice_spacing_um is not None
            else ("pipeline_summary.json" if "slice_spacing_um" in optics else "paper-default"),
            "estimates": estimates,
            "depth_source": depth_source,
            "diameter_source": "rim_diameter_um"
            if depth_source == "rim_z_um"
            else resolved["diameter_source"],
            "depth_repair": depth_repair,
            "frame_offset": frame_offset,
            "empty_frames_in_ledger": empty_frames,
            "observations": len(table),
            "tracks": table.track_id.nunique(),
            "linker_commit": LINKER_COMMIT,
            **({"association_unit_um": Units().pixel_pitch_um} if physical_gates else {}),
            **({"compact": True, "row_map_sha256": sha256(result.row_map)} if compact else {}),
        },
        output / "ra3d_link.json",
    )
    return result
