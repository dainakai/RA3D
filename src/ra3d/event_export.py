"""Report final contact coordinates in another depth reference without changing the detector run."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .config import GEOMETRY_COLUMNS, Units
from .event_depth import require_event_calibration
from .event_projection import DepthCalibration
from .io import read_table, require_columns, require_integer, require_unique, sha256, write_json, write_table
from .physical_tracks import units_from_run
from .tracks import optical_number

_EVENT = ["candidate_id", "review_rank", "score", "candidate_frame", *GEOMETRY_COLUMNS]
_ROLES = [
    "method",
    "triplet_action",
    "vanished_track_id",
    "survivor_track_id",
    "small_parent_track_id",
    "large_parent_track_id",
    "child_track_id",
]


def _source(record):
    if not isinstance(record, dict) or type(record.get("scene_id")) is not int:
        raise ValueError("Expected a run with one integer scene ID")
    method = record.get("method")
    if method == "trajectory":
        audit = record.get("audit")
        meta = audit.get("projection") if isinstance(audit, dict) else None
    elif method in ("triplets", "combined"):
        meta = record.get("calibration")
    else:
        raise ValueError("Expected a triplets, combined or trajectory run")
    if not isinstance(meta, dict):
        raise ValueError("Event export requires a calibrated run with an explicit depth origin")
    calibration = DepthCalibration(
        optical_number(meta.get("measurement_first_plane_um"), "measurement_first_plane_um"),
        optical_number(meta.get("event_origin_um"), "event_origin_um"),
    )
    if "normalization" in record:
        units = units_from_run(record)
        origin = record["normalization"]["event_origin_um"]
        if calibration != DepthCalibration(origin, origin):
            raise ValueError("Calibration differs from the normalized depth origin")
    else:
        values = record.get("units")
        if not isinstance(values, dict) or set(values) != set(vars(Units())):
            raise ValueError("Expected the acquisition units in run.json")
        units = Units(**{k: optical_number(v, k, positive=True) for k, v in values.items()})
    return calibration, units


def read_event_run(run, *, event_origin_um):
    """Validate a calibrated run and express its final events relative to the requested plane."""
    root = Path(run)
    destination = optical_number(event_origin_um, "event_origin_um")
    manifest = root / "run.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    calibration, units = _source(record)
    source = calibration.event_origin_um
    shift = source - destination
    if not math.isfinite(shift):
        raise ValueError("Depth origin difference must be finite")
    table = root / "predictions.parquet"
    digest = sha256(table)
    if record.get("predictions_sha256") != digest:
        raise ValueError("Prediction checksum differs from the run")
    events = read_table(table)
    if len(events) != record.get("rows"):
        raise ValueError("Prediction count differs from the run")
    scene = record["scene_id"]
    require_event_calibration(events, scene, calibration, units)
    require_unique(events, ["candidate_id"], name="predictions")
    require_integer(events, ["candidate_frame", "review_rank"], name="predictions")
    require_columns(events, ["score", *GEOMETRY_COLUMNS], name="predictions", finite=True)
    if events.candidate_id.isna().any() or not events.score.between(0, 1).all():
        raise ValueError("Expected candidate IDs and scores in [0, 1]")
    if not np.array_equal(events.review_rank, np.arange(1, len(events) + 1)):
        raise ValueError("Expected predictions in review rank order")

    result = events[[*_EVENT, *(k for k in _ROLES if k in events)]].copy()
    result.insert(0, "scene_id", scene)
    result["source_event_origin_um"] = source
    result["source_z_um"] = events.z_um
    result["event_origin_um"] = destination
    with np.errstate(over="ignore"):
        result["z_um"] = events.z_um.to_numpy(float) + shift
    require_columns(result, ["z_um"], name="exported events", finite=True)
    return result, dict(
        method=record["method"],
        scene_id=scene,
        rows=len(result),
        fps=units.fps,
        source_event_origin_um=source,
        event_origin_um=destination,
        depth_shift_um=shift,
        run_sha256=sha256(manifest),
        predictions_sha256=digest,
    )


def export_events(run, output, *, event_origin_um):
    """Keep one row per ranked proposal. Leave all intermediate coordinates in the input run."""
    out = Path(output)
    if out.exists():
        raise FileExistsError("Choose a new output directory for event export")
    result, source = read_event_run(run, event_origin_um=event_origin_um)
    out.mkdir(parents=True, exist_ok=False)
    parquet = write_table(result, out / "events.parquet")
    csv = write_table(result, out / "events.csv")
    report = dict(
        schema="ra3d.exported-events.v1",
        **source,
        events_parquet_sha256=sha256(parquet),
        events_csv_sha256=sha256(csv),
    )
    write_json(report, out / "export.json")
    return report
