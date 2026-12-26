"""Depth references for measured planes and final events."""

from __future__ import annotations

import math

from .io import require_columns


def require_event_calibration(table, scene, calibration, units):
    """Check every proposal against the recording and the scoring grid."""
    if len(table) and not any(key in table for key in ("scene_id", "synth_seed")):
        raise ValueError("Missing scene ID in predictions")
    for key in ("synth_seed", "scene_id"):
        if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
            raise ValueError("Predictions must come from the same scene")
    for key, expected in [
        ("measurement_first_plane_um", calibration.measurement_first_plane_um),
        ("event_origin_um", calibration.event_origin_um),
        ("projection_spacing_um", units.slice_spacing_um),
    ]:
        if key not in table or table[key].isna().any() or not table[key].eq(expected).all():
            raise ValueError(f"Use a calibrated run with matching {key}")


def align_event_depth(events, *, model_first_plane_um, measurement_first_plane_um):
    """Translate final event depths, leaving measured slices and raw candidate coordinates intact.

    Assumes identical slice spacing, geometry convention and truth origin. Apply
    after all ranking and coordinate models, once per acquisition. A model
    refitted at the current first plane already learns the appropriate offset.
    """
    model = float(model_first_plane_um)
    measured = float(measurement_first_plane_um)
    shift = measured - model
    if not all(math.isfinite(v) for v in (measured, model, shift)):
        raise ValueError("First-plane distances and their difference must be finite")
    if any(
        k in events
        for k in (
            "model_z_um",
            "model_z_um_before_refinement",
            "depth_shift_um",
            "model_first_plane_um",
            "measurement_first_plane_um",
        )
    ):
        raise ValueError("Event depths have already been aligned or contain alignment metadata")
    for key in ("synth_seed", "scene_id"):
        if key in events and events[key].nunique(dropna=False) > 1:
            raise ValueError("Align the event depths of one acquisition at a time")
    fields = ["z_um"]
    if "z_um_before_refinement" in events:
        fields.append("z_um_before_refinement")
    require_columns(events, ["candidate_frame", "score", *fields], name="event predictions", finite=True)
    result = events.copy()
    result["model_first_plane_um"] = model
    result["measurement_first_plane_um"] = measured
    result["depth_shift_um"] = shift
    for col in fields:
        result["model_" + col] = events[col]
        result[col] = events[col].to_numpy(float) + shift
    require_columns(result, fields, name="aligned depths", finite=True)
    return result
