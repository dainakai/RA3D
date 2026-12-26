"""Validate trajectory tables and adapt them to the paper's numerical kernels."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import Units
from .io import read_table, write_table, require_columns, sha256
from ._core.windows import ordered_observations
from ._core.candidates import Track, finite_difference


def read_tracks(source: str | Path) -> pd.DataFrame:
    return read_track_input(source)[0]


def optical_number(value, field: str, *, positive: bool = False) -> float:
    """Accept finite numeric JSON fields, excluding booleans and out-of-range integers."""
    try:
        number = float(value) if type(value) in (int, float) else math.nan
    except OverflowError:
        number = math.nan
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"Invalid {field}")
    return number


def measurement_grid(optics: dict) -> dict:
    """Preserve instrument metadata independently of the model's virtual units."""
    if not isinstance(optics, dict):
        raise ValueError("Expected a measurement grid object")
    grid = {}
    for key in ("image_size_px", "slice_count"):
        if key not in optics:
            continue
        value = optics[key]
        if key == "image_size_px" and isinstance(value, list):
            if len(value) != 2:
                raise ValueError("Expected [width, height] in optics.image_size_px")
            dims = value
        else:
            dims = [value]
        if not all(type(n) is int and 0 < n < 2**31 for n in dims):
            raise ValueError(f"Invalid optics.{key}")
        grid[key] = value
    if "wavelength_um" in optics:
        grid["wavelength_um"] = optical_number(optics["wavelength_um"], "optics.wavelength_um", positive=True)
    return grid


def linked_input(directory: str | Path) -> tuple[Path, dict[str, float]]:
    """Read the local link receipt and verify its raw table without following source paths."""
    tracks, geometry, _ = read_link_record(directory)
    return tracks, geometry


def read_link_record(directory: str | Path):
    """Also return the checked normalization record for calibrated track inference."""
    tracks, geometry, record = checked_link(directory)
    return tracks, geometry, record.get("normalization")


def checked_link(directory: str | Path):
    """Check a complete receipt and its colocated table, ignoring external paths."""
    root = Path(directory).expanduser()
    receipt = root / "ra3d_link.json"
    tracks = root / "trajectory3d.parquet"
    if not receipt.is_file() or not tracks.is_file():
        raise ValueError("A link run needs both ra3d_link.json and trajectory3d.parquet")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not record.get("trajectory_sha256"):
        raise ValueError(
            "Missing trajectory_sha256 in ra3d_link.json. Supply the track file and units directly."
        )
    if record["trajectory_sha256"] != sha256(tracks):
        raise ValueError("trajectory3d.parquet checksum differs from ra3d_link.json")
    geometry = {}
    for key in ("pixel_pitch_um", "slice_spacing_um", "measurement_first_plane_um"):
        if key == "measurement_first_plane_um" and key not in record:
            continue
        geometry[key] = optical_number(
            record.get(key), f"{key} in ra3d_link.json", positive=key != "measurement_first_plane_um"
        )
    if "measurement_grid" in record:
        grid = measurement_grid(record["measurement_grid"])
        if not grid or grid != record["measurement_grid"] or "normalization" in record:
            raise ValueError("Invalid measurement_grid in ra3d_link.json")
    if "association_unit_um" in record and (
        record["association_unit_um"] != Units().pixel_pitch_um or "normalization" in record
    ):
        raise ValueError("Invalid association_unit_um in ra3d_link.json")
    if "normalization" in record:
        from .physical_tracks import read_normalization

        read_normalization(record["normalization"], geometry)
    return tracks, geometry, record


def read_track_input(source: str | Path) -> tuple[pd.DataFrame, Path | None]:
    """Return validated tracks and a potential review copy if ordering and names survived."""
    source = Path(source)
    if source.is_dir():
        parts = []
        for path in sorted(source.glob("path_*.csv")):
            frame = read_table(path)
            frame["track_id"] = int(path.stem.split("_")[-1])
            parts.append(frame)
        if not parts:
            raise ValueError(f"No path_*.csv trajectories in {source}")
        frame = pd.concat(parts, ignore_index=True)
    else:
        frame = read_table(source)
    table = _validate_tracks(frame)
    unchanged = table is frame and source.suffix == ".parquet" and source.is_file()
    return table, source if unchanged else None


def read_detector_input(source, *, normalization, compact):
    """Keep exactly the same input fingerprint for in-memory and staged normalization."""
    from .physical_tracks import NormalizedRecording

    if isinstance(source, NormalizedRecording):
        if normalization != source.normalization:
            raise ValueError("Inconsistent normalized recording and detector metadata")
        # Serialize once to establish the same identity as normalize-tracks.
        # Only review mode retains the snapshot during prediction.
        snapshot = source.table.to_parquet(index=False, compression="zstd")
        return source.table, None if compact else snapshot, hashlib.sha256(snapshot).hexdigest()
    digest = sha256(source) if Path(source).is_file() else None
    raw, unchanged = read_track_input(source)
    return raw, unchanged, digest


def _review_parquet(source, table):
    """Only preserve the ordinary compressed, index-free numeric layout we write."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not all(isinstance(d, np.dtype) and d.kind in "iuf" for d in table.dtypes):
        return False
    metadata = pq.read_metadata(source)
    if set(metadata.metadata or {}) != {b"ARROW:schema", b"pandas"}:
        return False
    schema = pa.Schema.from_pandas(table, preserve_index=False)
    if not metadata.schema.to_arrow_schema().equals(schema, check_metadata=True):
        return False
    return all(
        metadata.row_group(group).column(column).compression == "ZSTD"
        for group in range(metadata.num_row_groups)
        for column in range(metadata.num_columns)
    )


def write_review_tracks(table, path, *, unchanged, input_sha256):
    """Make an independent copy, verifying the bytes before publishing the review file."""
    inline = isinstance(unchanged, bytes)
    if unchanged is None or input_sha256 is None or (not inline and not _review_parquet(unchanged, table)):
        return write_table(table, path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=path.parent, prefix=".ra3d-") as staging:
        partial = Path(staging) / path.name
        with BytesIO(unchanged) if inline else unchanged.open("rb") as src, partial.open("xb") as dst:
            for block in iter(lambda: src.read(1024**2), b""):
                digest.update(block)
                dst.write(block)
        if digest.hexdigest() != input_sha256:
            raise ValueError("Input tracks changed during inference")
        partial.replace(path)
    return path


def require_paired_tracks(tracks, raw):
    """Check sorted observation identities without requiring identical integer widths."""
    if len(raw) != len(tracks) or any(
        not np.array_equal(raw[key].to_numpy(), tracks[key].to_numpy()) for key in ("track_id", "frame")
    ):
        raise ValueError("Candidate and feature tracks must share the same track_id and frame keys")


_LINKER_COLUMNS = {"track_id", "frame", "seg_xc", "seg_yc", "x_lap", "y_lap", "slice", "diameter_px"}


def read_linker_tracks(source: str | Path) -> pd.DataFrame:
    """Read the combined Linker output once rather than reopening one CSV per track."""
    rows = pd.read_csv(source, usecols=_LINKER_COLUMNS.__contains__, float_precision="round_trip")
    return _linker_tracks(rows)


def _linker_tracks(rows: pd.DataFrame) -> pd.DataFrame:
    """Convert a private copy of the selected Linker columns to RA3D observations."""
    # Compact paths store Python floats. Linker's fallback x_lap/y_lap are
    # float32 values written with fewer digits in the combined CSV.
    for axis in "xy":
        seg = f"seg_{axis}c"
        values = rows[seg] if seg in rows else rows[f"{axis}_lap"].astype(np.float32)
        rows[axis] = values.astype(float)
    rows[["slice", "diameter_px"]] = rows[["slice", "diameter_px"]].astype(float)
    table = rows[["frame", "x", "y", "slice", "diameter_px", "track_id"]].rename(columns={"slice": "z"})
    return _validate_tracks(table)


def _validate_tracks(frame: pd.DataFrame) -> pd.DataFrame:
    if {"xc", "yc", "slice"}.issubset(frame) and "x" not in frame:
        frame = frame.rename(columns={"xc": "x", "yc": "y", "slice": "z"})
    require_columns(frame, ["track_id", "frame", "x", "y", "z", "diameter_px"], name="tracks", finite=True)
    ordered = ordered_observations(frame)
    if frame.empty:
        raise ValueError("Trajectory table is empty")
    if (frame["diameter_px"] <= 0).any() or (frame["track_id"] < 0).any():
        raise ValueError("Track IDs must be nonnegative and particle diameters positive")
    if ordered.index.identical(pd.RangeIndex(len(ordered))):
        return ordered
    return ordered.reset_index(drop=True)


def trajectory_objects(table: pd.DataFrame) -> tuple[dict[int, Track], pd.DataFrame]:
    tracks = {}
    parts = []
    for track_id, original in table.groupby("track_id", sort=True):
        part = original.copy()
        frames = part["frame"].to_numpy(np.int32)
        for axis in "xyz":
            velocity = "v" + axis
            if velocity not in part or not np.isfinite(part[velocity].to_numpy(float)).all():
                part[velocity] = finite_difference(frames, part[axis].to_numpy(float))
        tracks[int(track_id)] = Track(
            int(track_id),
            frames,
            *(part[col].to_numpy(float) for col in ["x", "y", "z", "diameter_px", "vx", "vy", "vz"]),
            part["postOutProb"].to_numpy(float) if "postOutProb" in part else None,
        )
        parts.append(part)
    return tracks, pd.concat(parts, ignore_index=True)


def materialize_tracks(table: pd.DataFrame, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for track_id, frame in table.groupby("track_id", sort=True):
        write_table(frame.drop(columns="track_id"), directory / f"path_{int(track_id):08d}.csv")
    return directory


def from_physical(
    table: pd.DataFrame, units: Units, *, z_origin_um: float, xy_origin_px: float = 1.0
) -> pd.DataFrame:
    """Convert physical measurements; z_origin_um is the physical position of slice 1."""
    require_columns(table, ["track_id", "frame", "x_um", "y_um", "z_um", "diameter_um"], finite=True)
    result = table[["track_id", "frame"]].copy()
    result["x"] = table.x_um / units.pixel_pitch_um + xy_origin_px
    result["y"] = table.y_um / units.pixel_pitch_um + xy_origin_px
    result["z"] = (table.z_um - z_origin_um) / units.slice_spacing_um + 1.0
    result["diameter_px"] = table.diameter_um / units.pixel_pitch_um
    return result
