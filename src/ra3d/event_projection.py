"""Optional final localization from incoming center-of-volume and outgoing child fits."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from ._core.windows import TrackIndex, median
from .config import GEOMETRY_COLUMNS, KEY_COLUMNS
from .io import require_columns, require_integer, require_unique

_SPANS = ((3, 16), (6, 30))
_BEFORE = [f"{key}_before_refinement" for key in ["candidate_frame", *GEOMETRY_COLUMNS]]
_ORIGINAL = [f"{key}_before_projection" for key in GEOMETRY_COLUMNS]
_Z_TOLERANCE = 250.0
_XY_TOLERANCE = 25.0


def _projections(events, motion):
    """Predict both positions at the final instant from each of two time windows."""
    if not events.index.equals(motion.index):
        raise ValueError("Proposals and motion fits must be aligned")
    base = events[_BEFORE[1:]].to_numpy(dtype=float, copy=True)
    if "model_z_um_before_refinement" in events:
        base[:, 2] = events.model_z_um_before_refinement.to_numpy(float)
    dt = (events.candidate_frame - events.candidate_frame_before_refinement).to_numpy()[:, None]
    estimates = []
    for kind in ("child", "center"):
        for _, span in _SPANS:

            def vector(key):
                return motion[[f"motion{span}_{key}_{axis}" for axis in "xyz"]].to_numpy(float)

            velocity = vector("child_velocity")
            if kind == "center":
                velocity = velocity + vector("velocity_change")
            estimates.append(base + vector(kind + "_offset") + dt * velocity)
    return np.stack(estimates, axis=1)


def _has_both(mask):
    """Two fits of the same path alone cannot establish agreement across contact."""
    return mask[:, :2].any(axis=1) & mask[:, 2:].any(axis=1)


@dataclass(frozen=True)
class DepthCalibration:
    """Camera distances of the first one-based slice and the desired zero of event depth."""

    measurement_first_plane_um: float
    event_origin_um: float

    def __post_init__(self):
        a, b = self.measurement_first_plane_um, self.event_origin_um
        if not all(math.isfinite(v) for v in (a, b, a - b)):
            raise ValueError("The first plane and event origin must be finite")

    def offset_um(self, units):
        """Add this to slice index times spacing, accounting for one-based slice numbers."""
        shift = self.measurement_first_plane_um - self.event_origin_um - units.slice_spacing_um
        if not math.isfinite(shift):
            raise ValueError("The offset for one-based slices must be finite")
        return shift

    def check_acquisition(self, acquisition):
        """Reject a conflicting physical origin before reading images or scoring events."""
        if acquisition is not None and acquisition.reconstruction_start_um != self.measurement_first_plane_um:
            raise ValueError("Measurement first plane differs from the acquisition")


@dataclass(frozen=True)
class EventProjection(DepthCalibration):
    """Estimate a contact location from fitted incoming and outgoing trajectories."""

    blend_xy: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.blend_xy, bool):
            raise ValueError("blend_xy must be boolean")

    def audit(self, events):
        return {
            "measurement_first_plane_um": self.measurement_first_plane_um,
            "event_origin_um": self.event_origin_um,
            "blend_xy": self.blend_xy,
            "z_tolerance_um": _Z_TOLERANCE,
            "xy_tolerance_um": _XY_TOLERANCE,
            "z_supported": int(events.projected_z.sum()),
            "xy_blended": int(events.projected_xy.sum()),
        }

    def _validate(self, events):
        for key in ("synth_seed", "scene_id"):
            if key in events and events[key].nunique(dropna=False) > 1:
                raise ValueError("Project one acquisition at a time")
        if any(
            k in events
            for k in [*_ORIGINAL, "projected_z", "projected_xy", "event_origin_um", "projection_spacing_um"]
        ):
            raise ValueError("Event positions have already been projected or contain projection metadata")
        if "measurement_first_plane_um" in events:
            if not events.measurement_first_plane_um.eq(self.measurement_first_plane_um).all():
                raise ValueError("First plane differs from the prior depth alignment")
        require_columns(events, GEOMETRY_COLUMNS, name="refined events")
        if not events.empty:
            require_integer(
                events, [*KEY_COLUMNS, "candidate_frame_before_refinement"], name="refined events"
            )
            require_columns(
                events, [*GEOMETRY_COLUMNS, *_BEFORE, "score"], name="refined events", finite=True
            )
            if events.vanished_track_id.eq(events.survivor_track_id).any():
                raise ValueError("Each proposal must have two different tracks")

    def _apply(self, events, estimates, units):
        """Keep the existing model estimate wherever the extrapolations disagree."""
        estimates[:, :, 2] += self.offset_um(units)
        center = np.column_stack([median(v, np.isfinite(v)) for v in np.moveaxis(estimates, 2, 0)])
        residual = estimates - center[:, None, :]
        use_z = _has_both(abs(residual[:, :, 2]) <= _Z_TOLERANCE)
        use_xy = _has_both(np.linalg.norm(residual[:, :, :2], axis=2) <= _XY_TOLERANCE) & self.blend_xy
        result = events.copy()
        for key, original in zip(GEOMETRY_COLUMNS, _ORIGINAL, strict=True):
            result[original] = events[key]
        result["z_um"] = np.where(use_z, center[:, 2], events.z_um.to_numpy(float))
        if self.blend_xy:
            for j, key in enumerate(GEOMETRY_COLUMNS[:2]):
                old = events[key].to_numpy(float)
                result[key] = np.where(use_xy, 0.5 * (old + center[:, j]), old)
        result["projected_z"] = use_z
        result["projected_xy"] = use_xy
        result["measurement_first_plane_um"] = float(self.measurement_first_plane_um)
        result["event_origin_um"] = float(self.event_origin_um)
        result["projection_spacing_um"] = float(units.slice_spacing_um)
        require_columns(result, GEOMETRY_COLUMNS, name="projected events", finite=True)
        return result

    def from_motion(self, events, motion, units):
        """Reuse signed fits at inference without rereading tracks or changing any scores."""
        self._validate(events)
        estimates = _projections(events, motion) if len(events) else np.empty((0, 4, 3))
        return self._apply(events, estimates, units)

    @staticmethod
    def check_track_keys(events, raw_tracks):
        """Match the unrefined proposal keys to the acquisition used for projection."""
        require_integer(events, ["candidate_frame_raw", "vanished_end_frame"], name="refined events")
        require_unique(events, [*KEY_COLUMNS[:2], "candidate_frame_raw"], name="refined events")
        index = TrackIndex(raw_tracks)
        vanished = index.find(events.vanished_track_id.to_numpy(np.int64))
        survivor = index.find(events.survivor_track_id.to_numpy(np.int64))
        raw_time = events.candidate_frame_raw.to_numpy(np.int64)
        lookup = np.minimum(index.lower_bound(survivor, raw_time), index.ends[survivor])
        if not np.array_equal(index.frames[lookup], raw_time) or not np.array_equal(
            index.frames[index.ends[vanished]], events.vanished_end_frame.to_numpy(np.int64)
        ):
            raise ValueError("Raw track times do not match the original proposals")
        return index

    def from_tracks(self, events, raw_tracks, units):
        """Reconstruct the same signed motion from raw observations for a saved prediction table."""
        from .extended_motion import _transfer

        self._validate(events)
        if events.empty:
            return self._apply(events, np.empty((0, 4, 3)), units)
        index = self.check_track_keys(events, raw_tracks)
        # Refit around the first correction, not at the final integer estimate.
        estimates = []
        for start in range(0, len(events), 4096):
            block = events.iloc[start : start + 4096].reset_index(drop=True)
            initial = block[KEY_COLUMNS].copy()
            for key in ("candidate_frame", *GEOMETRY_COLUMNS):
                initial[key] = block[key + "_before_refinement"]
            if "model_z_um_before_refinement" in block:
                initial["z_um"] = block.model_z_um_before_refinement
            motion = []
            for inner, outer in _SPANS:
                _, _, directions = _transfer(index, initial, units, inner, outer, directional=True)
                motion.append(directions.add_prefix(f"motion{outer}_"))
            estimates.append(_projections(block, pd.concat(motion, axis=1)))
        return self._apply(events, np.concatenate(estimates), units)
