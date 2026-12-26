"""Keep the pinned Linker's input and association path, replacing its final file writer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import Units
from .io import require_columns, write_json, write_table
from .tracks import _LINKER_COLUMNS, _linker_tracks


@dataclass(frozen=True)
class CompactLinkResult:
    output_dir: Path
    trajectory_parquet: Path
    row_map: Path
    diagnostics_json: Path
    summary_json: Path

    def summary(self):
        return json.loads(self.summary_json.read_text(encoding="utf-8"))


def _scale_for_association(frame, pitch):
    """Use the reference length unit for Linker's flow, size costs, gates and depth repair."""
    unit = Units().pixel_pitch_um
    if pitch == unit:
        return
    require_columns(frame, ["z_um"], name="calibrated particles", finite=True)
    # Keep full-precision exports separate from Linker's float32 working positions.
    # The fallback for absent segmentation coordinates is resolved by the writer.
    for axis in "xy":
        seg = f"seg_{axis}c"
        if seg in frame:
            frame[f"_sensor_{seg}"] = frame[seg]
        else:
            frame[f"_sensor_{axis}c"] = frame[f"{axis}c"]
            lap = f"{axis}_lap"
            if lap in frame:
                frame[f"_sensor_{lap}"] = frame[lap]
    frame["_sensor_diameter_px"] = frame["diameter_px"]
    # Global flow uses the boxes, even when association uses the segmented centers.
    for key in ("xc", "yc", "seg_xc", "seg_yc", "x_lap", "y_lap", "w", "h", "diameter_px"):
        if key in frame:
            frame[key] = frame[key].to_numpy(float) * (pitch / unit)
    frame["z_lap"] = frame["z_um"] / unit


def _write_tracks(frame, track_ids, out_dir, args):
    """Preserve the per-observation provenance even when the wide CSVs are omitted."""
    rows = frame.loc[:, frame.columns.isin(_LINKER_COLUMNS)].copy()
    if "_sensor_diameter_px" in frame:
        rows["diameter_px"] = frame["_sensor_diameter_px"]
        for axis in "xy":
            seg = f"seg_{axis}c"
            if seg in rows:
                rows[seg] = frame[f"_sensor_{seg}"]
            else:
                values = frame[f"_sensor_{axis}c"]
                lap = f"_sensor_{axis}_lap"
                if args.xy_source == "x_lap" and lap in frame:
                    values = frame[lap].where(np.isfinite(frame[lap]), values)
                rows[f"{axis}_lap"] = values.astype(np.float32)
    # Linker exports int32 IDs in the full CSV. The RA3D reader parses them as int64.
    ids = track_ids.astype(np.int32).astype(np.int64)
    if not np.array_equal(ids, track_ids):
        raise ValueError("Track ID outside the Linker output range")
    rows["track_id"] = ids
    table = _linker_tracks(rows)
    write_table(table, out_dir / "trajectory3d.parquet")
    mapping = frame[["frame", "row_id"]].assign(track_id=ids)
    if args.depth_repair == "split":
        mapping["linker_parent_track_id"] = frame.linker_parent_track_id.to_numpy(np.int64)
    write_table(mapping, out_dir / "row_map.parquet")
    summary = (
        table.groupby("track_id")
        .frame.agg(len="size", frame_first="min", frame_last="max")
        .reset_index()
        .sort_values(["len", "track_id"], ascending=[False, True])
    )
    write_table(summary, out_dir / "tracks_summary.csv")
    return {
        "trajectory_parquet": str(out_dir / "trajectory3d.parquet"),
        "row_map": str(out_dir / "row_map.parquet"),
        "tracks_summary": str(out_dir / "tracks_summary.csv"),
        "row_count": len(table),
        "track_count": len(summary),
    }


def compact_link(source, temporary, *, physical_gates=False, **options):
    """Use Linker's validated plan and both of its usual floating-point CSV conversions."""
    from holod3_linker import link_holod3_output, prepare_holod3_input

    plan = link_holod3_output(source, dry_run=True, **options)
    command = plan["command"]
    directory = options["output_dir"]
    if command[:7] != [
        sys.executable,
        "-m",
        "holod3_linker.linker",
        "--input",
        plan["link_input_csv"],
        "--out-dir",
        str(directory),
    ]:
        raise RuntimeError("Unsupported Linker command. Use the pinned tracking extra or omit --compact.")
    prepared = prepare_holod3_input(source, pixel_pitch_um=options["pixel_pitch_um"])
    if prepared.metadata() != plan["source"]:
        raise ValueError("Linker measurement metadata changed during preparation")
    if "_sensor_diameter_px" in prepared.frame:
        raise ValueError("The column _sensor_diameter_px is reserved for calibrated association")
    if physical_gates:
        _scale_for_association(prepared.frame, prepared.pixel_pitch_um)
        plan["parameters"]["association_unit_um"] = Units().pixel_pitch_um
    csv_path = prepared.write_csv(temporary / "link_input.csv")
    del prepared
    # Only the short-lived child changes its writer. Other callers in this Python
    # process and default runs still get the complete Linker output contract.
    subprocess.run(
        [sys.executable, "-m", "ra3d._compact_link", "--input", str(csv_path), *command[5:]],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    result = CompactLinkResult(
        directory,
        directory / "trajectory3d.parquet",
        directory / "row_map.parquet",
        directory / "depth3d_link_diagnostics.json",
        directory / "compact_link_summary.json",
    )
    if not result.trajectory_parquet.is_file() or not result.row_map.is_file():
        raise RuntimeError("Linker did not produce the compact trajectory and observation tables")
    diagnostics = json.loads(result.diagnostics_json.read_text(encoding="utf-8"))
    counts = {
        "rows": diagnostics["rows"],
        "frames": diagnostics["frames"],
        "tracks": diagnostics["output"]["track_count"],
    }
    outputs = diagnostics["output"].copy()
    if options["depth_repair"] != "off":
        counts["depth_cuts"] = diagnostics["depth_repair"]["cut_count"]
        outputs["depth_link_cuts_csv"] = str(directory / "depth_link_cuts.csv")
    write_json(
        {
            "schema": "ra3d.link.compact.v1",
            "source": plan["source"],
            "parameters": plan["parameters"],
            "outputs": outputs,
            "counts": counts,
        },
        result.summary_json,
    )
    return result


if __name__ == "__main__":
    from holod3_linker import linker

    options = linker.parse_args()
    destination = Path(options.out_dir).resolve()
    if sys.argv[1:5] != ["--input", str(Path(options.input).resolve()), "--out-dir", str(destination)]:
        raise ValueError("Compact linking requires the input and destination selected by RA3D")
    if options.overwrite or (destination.exists() and any(destination.iterdir())):
        raise FileExistsError("Compact linking requires an empty output directory without --overwrite")
    linker.write_track_outputs = _write_tracks
    linker.main()
