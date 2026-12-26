"""Express physical observations in the fixed coordinate system of the supplied v6 models."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .config import Units
from .io import read_table, require_columns, require_integer, sha256, write_json, write_table
from .tracks import _validate_tracks, checked_link, measurement_grid, optical_number

_PITCH = 10.0
_STEP = 100.0
_SCALES = ("pixel_pitch_um", "slice_spacing_um", "measurement_first_plane_um")
_UM = {"x_um": "x", "y_um": "y", "z_um": "z", "diameter_um": "diameter_px"}
_SPEEDS = {f"v{axis}_um_frame": f"v{axis}" for axis in "xyz"}
_SCHEMA = "ra3d.normalized-tracks.v1"


@dataclass(frozen=True, kw_only=True)
class DetectorUnits(Units):
    """Virtual sampling for track features. The field can have noninteger dimensions."""

    image_size_px: float = 1024.0
    field_height_um: float
    depth_min_um: float | None = None
    depth_max_um: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if (self.pixel_pitch_um, self.slice_spacing_um) != (_PITCH, _STEP):
            raise ValueError("Expected the supplied models' 10 and 100 µm coordinate scales")
        optical_number(self.field_height_um, "field_height_um", positive=True)
        if self.depth_min_um is not None or self.depth_max_um is not None:
            lo = optical_number(self.depth_min_um, "depth_min_um")
            hi = optical_number(self.depth_max_um, "depth_max_um")
            if lo >= hi:
                raise ValueError("depth_min_um must be less than depth_max_um")

    @property
    def height_um(self):
        return self.field_height_um

    def candidate_parameters(self):
        args = super().candidate_parameters()
        # An unknown depth extent provides no evidence that a track left in Z.
        near, far = -math.inf, math.inf
        if self.depth_min_um is not None:
            near = 1 + self.depth_min_um / _STEP
            far = 1 + self.depth_max_um / _STEP
        args.field_bounds = ([0, 0, near], [self.image_size_px, self.field_height_um / _PITCH, far])
        return args


def _scales(pixel_pitch_um, slice_spacing_um, measurement_first_plane_um):
    values = (pixel_pitch_um, slice_spacing_um, measurement_first_plane_um)
    if all(v is None for v in values):
        return None
    return {
        key: optical_number(value, key, positive=key != "measurement_first_plane_um")
        for key, value in zip(_SCALES, values)
    }


def normalize_tracks(
    table: pd.DataFrame,
    *,
    event_origin_um: float,
    pixel_pitch_um: float | None = None,
    slice_spacing_um: float | None = None,
    measurement_first_plane_um: float | None = None,
    via_micrometres: bool = False,
) -> pd.DataFrame:
    """Convert µm coordinates or explicitly calibrated indices without resampling observations.

    Physical X/Y use the event coordinate system. Physical Z and event_origin_um share
    a datum. For indices Z is one-based. Optional velocity components are per frame.
    Pass all three acquisition settings for indices or none for physical tables.
    For an indexed table, via_micrometres follows the float64 operations of
    exporting positions in µm relative to the event origin and reading them back.
    """
    origin = optical_number(event_origin_um, "event_origin_um")
    scales = _scales(pixel_pitch_um, slice_spacing_um, measurement_first_plane_um)
    if not table.columns.is_unique:
        raise ValueError("Trajectory column names must be unique")
    physical = scales is None
    if type(via_micrometres) is not bool or (physical and via_micrometres):
        raise ValueError("Use --via-micrometres only to convert indexed tracks")
    forbidden = set(_UM.values()) | set(_SPEEDS.values()) if physical else set(_UM) | set(_SPEEDS)
    mixed = (forbidden | {"xc", "yc", "slice"}).intersection(table)
    if mixed:
        raise ValueError(f"Ambiguous trajectory units. Remove incompatible columns {sorted(mixed)}")
    required = ["track_id", "frame", *(_UM if physical else _UM.values())]
    optional = ["scene_id", "synth_seed", "postOutProb", *(_SPEEDS if physical else _SPEEDS.values())]
    columns = [*required, *(key for key in optional if key in table)]
    require_columns(table, required, name="tracks")
    for key in columns:
        if table[key].dtype.kind not in "iuf":
            raise ValueError(f"Expected a numeric tracks.{key}")
    require_columns(table, columns, name="tracks", finite=True)
    ids = [key for key in ("track_id", "frame", "scene_id", "synth_seed") if key in table]
    require_integer(table, ids, name="tracks")
    for key in ids:
        if (table[key] < -(2**63)).any() or (table[key] >= 2**63).any():
            raise ValueError(f"tracks.{key} exceeds the signed 64-bit range")
    for key in ids[2:]:
        if table[key].nunique() > 1:
            raise ValueError("Supply observations from one recording at a time")
    result = table[ids].copy()
    if "postOutProb" in table:
        result["postOutProb"] = table["postOutProb"]
    pitch, step, first = (1.0, 1.0, 0.0) if physical else (scales[k] for k in _SCALES)
    for source, target in {**_UM, **_SPEEDS}.items():
        key = source if physical else target
        if key not in table:
            continue
        values = table[key].to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            if target == "z":
                if physical:
                    values = 1 + (values - origin) / _STEP
                elif via_micrometres or step != _STEP or first != origin:
                    values = 1 + ((values - 1) * step + (first - origin)) / _STEP
            elif physical:
                values = values / (_STEP if target == "vz" else _PITCH)
            elif via_micrometres:
                # Combining the factors here can change low bits before smoothing.
                values = (values * step) / _STEP if target == "vz" else (values * pitch) / _PITCH
            else:
                values = values * (step / _STEP if target == "vz" else pitch / _PITCH)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite normalized values in {key}")
        result[target] = values
    return _validate_tracks(result)


def detector_units(record):
    """Build v6 feature geometry from the physical field, independent of sensor sampling."""
    return DetectorUnits(
        fps=optical_number(record.get("fps"), "fps", positive=True),
        image_size_px=optical_number(record.get("field_width_um"), "field_width_um", positive=True) / _PITCH,
        field_height_um=record.get("field_height_um"),
        depth_min_um=record.get("depth_min_um"),
        depth_max_um=record.get("depth_max_um"),
    )


def _field_dimensions(grid, pitch, width, height):
    size = grid.get("image_size_px")
    if size is not None:
        x, y = size if isinstance(size, list) else (size, size)
        for axis, value, measured in (("width", width, x * pitch), ("height", height, y * pitch)):
            if value is not None and not math.isclose(value, measured, rel_tol=1e-10):
                raise ValueError(f"--field-{axis}-um conflicts with the measured field ({measured})")
        return x * pitch, y * pitch
    if width is None:
        raise ValueError("Supply --field-width-um unless the link run records image dimensions")
    return width, width if height is None else height


def read_normalization(record, geometry):
    """Validate source and model coordinates separately. Never open paths from a receipt."""
    if not isinstance(record, dict) or record.get("schema") != _SCHEMA:
        raise ValueError("Invalid normalization schema")
    digest = record.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid normalization source_sha256")
    expected = {
        "schema",
        "source_sha256",
        "coordinates",
        "event_origin_um",
        "field_width_um",
        "field_height_um",
        "depth_min_um",
        "depth_max_um",
        "fps",
        *_SCALES,
    }
    if "measurement_grid" in record:
        expected.add("measurement_grid")
        grid = measurement_grid(record["measurement_grid"])
        if not grid or grid != record["measurement_grid"] or record.get("coordinates") != "indices":
            raise ValueError("Invalid source measurement_grid")
    if "association_unit_um" in record:
        expected.add("association_unit_um")
        if record["association_unit_um"] != _PITCH or record.get("coordinates") != "indices":
            raise ValueError("Invalid source association_unit_um")
    if "via_micrometres" in record:
        expected.add("via_micrometres")
        if record["via_micrometres"] is not True or record.get("coordinates") != "indices":
            raise ValueError("Invalid via_micrometres flag for normalized input")
    if set(record) != expected:
        raise ValueError("Unexpected or missing fields in normalized input")
    source = record.get("coordinates")
    scales = _scales(*(record.get(k) for k in _SCALES))
    if source != ("micrometres" if scales is None else "indices"):
        raise ValueError("Inconsistent source coordinates in normalization")
    origin = optical_number(record.get("event_origin_um"), "event_origin_um")
    if geometry != dict(zip(_SCALES, (_PITCH, _STEP, origin))):
        raise ValueError("Inconsistent model coordinates in normalized ra3d_link.json")
    detector_units(record)
    if "measurement_grid" in record:
        _field_dimensions(grid, scales["pixel_pitch_um"], record["field_width_um"], record["field_height_um"])
    return record


def units_from_run(run):
    """Read and cross-check the virtual scales stored with a set of predictions."""
    info = run.get("normalization")
    if not isinstance(info, dict):
        raise ValueError("Expected the normalization record from a physical track run")
    read_normalization(info, dict(zip(_SCALES, (_PITCH, _STEP, info.get("event_origin_um")))))
    units = detector_units(info)
    if run.get("units") != vars(units):
        raise ValueError("Inconsistent field or units in normalized run.json")
    return units


def check_manual_input(source):
    """Avoid silently discarding the field size and depth reference of a normalized run."""
    if source is None:
        return
    path = Path(source)
    if path.name != "trajectory3d.parquet":
        return
    receipt = path.with_name("ra3d_link.json")
    if receipt.is_file() and "normalization" in json.loads(receipt.read_text(encoding="utf-8")):
        raise ValueError("Already normalized. Pass this directory directly to inference with --link-run")


@dataclass(frozen=True)
class NormalizedRecording:
    """One ordered table with its validated source and detector coordinates."""

    table: pd.DataFrame
    normalization: dict
    geometry: dict


def read_normalized_recording(
    *,
    physical_tracks=None,
    tracks=None,
    link_run=None,
    event_origin_um,
    field_width_um=None,
    fps,
    field_height_um=None,
    depth_min_um=None,
    depth_max_um=None,
    pixel_pitch_um=None,
    slice_spacing_um=None,
    measurement_first_plane_um=None,
    via_micrometres=False,
):
    """Read and normalize one input for either immediate inference or a reusable export."""
    if sum(value is not None for value in (physical_tracks, tracks, link_run)) != 1:
        raise ValueError("Select one physical table, indexed table or link run")
    settings = dict(zip(_SCALES, (pixel_pitch_um, slice_spacing_um, measurement_first_plane_um)))
    grid = {}
    digest = None
    if link_run is not None:
        source, observed, receipt = checked_link(link_run)
        if "normalization" in receipt:
            raise ValueError("Already normalized. Pass this directory directly to inference with --link-run")
        grid = receipt.get("measurement_grid", {})
        digest = receipt["trajectory_sha256"]
        for key, value in observed.items():
            if settings[key] is not None and settings[key] != value:
                raise ValueError(f"--{key.replace('_', '-')} conflicts with ra3d_link.json ({value})")
            settings[key] = value
    else:
        source = Path(physical_tracks if physical_tracks is not None else tracks).expanduser()
        check_manual_input(source)
    if physical_tracks is not None and any(v is not None for v in settings.values()):
        raise ValueError("Physical coordinates must not be scaled again with pixel or slice settings")
    if type(via_micrometres) is not bool or (physical_tracks is not None and via_micrometres):
        raise ValueError("Use --via-micrometres only to convert indexed tracks")
    if physical_tracks is None and any(v is None for v in settings.values()):
        raise ValueError("Indexed tracks require pixel pitch, slice spacing and --measurement-first-plane-um")
    if not source.is_file():
        raise ValueError("Supply a single CSV or Parquet trajectory table")
    field_width_um, field_height_um = _field_dimensions(
        grid, settings["pixel_pitch_um"], field_width_um, field_height_um
    )
    if depth_min_um is None and depth_max_um is None and grid.get("slice_count", 0) > 1:
        depth_min_um = settings["measurement_first_plane_um"] - event_origin_um
        depth_max_um = depth_min_um + (grid["slice_count"] - 1) * settings["slice_spacing_um"]
    digest = digest or sha256(source)
    info = dict(
        schema=_SCHEMA,
        source_sha256=digest,
        coordinates="micrometres" if physical_tracks is not None else "indices",
        event_origin_um=event_origin_um,
        field_width_um=field_width_um,
        field_height_um=field_height_um,
        depth_min_um=depth_min_um,
        depth_max_um=depth_max_um,
        fps=fps,
        **settings,
    )
    if grid:
        info["measurement_grid"] = grid
    if via_micrometres:
        info["via_micrometres"] = True
    if link_run is not None and "association_unit_um" in receipt:
        info["association_unit_um"] = receipt["association_unit_um"]
    geometry = dict(zip(_SCALES, (_PITCH, _STEP, event_origin_um)))
    read_normalization(info, geometry)
    table = normalize_tracks(
        read_table(source), event_origin_um=event_origin_um, via_micrometres=via_micrometres, **settings
    )
    if sha256(source) != digest:
        raise ValueError("Source tracks changed during normalization")
    return NormalizedRecording(table, info, geometry)


def normalize_file(output, **options):
    """Write a portable input using the same options as read_normalized_recording."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty normalization directory")
    recording = read_normalized_recording(**options)
    table = recording.table
    path = write_table(table, output / "trajectory3d.parquet")
    record = dict(
        **recording.geometry,
        trajectory_sha256=sha256(path),
        observations=len(table),
        tracks=table.track_id.nunique(),
        normalization=recording.normalization,
    )
    write_json(record, output / "ra3d_link.json")
    return record
