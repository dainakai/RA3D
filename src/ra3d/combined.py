"""Run the two calibrated v6 detectors from one raw track table."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from .config import Units
from .event_projection import DepthCalibration, EventProjection
from .smoothing import SmoothingOptions, smooth_tracks
from .track_model import TrackDetector
from .tracks import _validate_tracks, read_detector_input
from .tree_acceleration import tree_accelerator
from .triplet_fusion import combine_triplets
from .triplet_model import TripletDetector, _check_scene, _triplet_output, _write_triplet_run


class CombinedDetector:
    """Load the v6 models and their matched onset classifier and training ranks once."""

    def __init__(self, models):
        root = Path(models).expanduser()
        self.triplets = TripletDetector(root / "contact-delayed", onset_model=root / "onset")
        self.trajectory = TrackDetector(root / "trajectory", rank_reference=root / "ranks")
        if (
            self.triplets.config["schema"] != "ra3d.triplets.v6"
            or self.trajectory.config["schema"] != "ra3d.trajectory.v6"
        ):
            raise ValueError("Combined inference requires a v6 triplet model and a v6 trajectory model")

    def predict(
        self,
        tracks,
        *,
        scene_id,
        calibration: DepthCalibration,
        units=Units(),
        cpu_threads=4,
        tree_device="cpu",
        selection="auto",
        keep_alternatives=False,
        stable_depth_features=False,
        progress=None,
    ):
        """Smooth one recording in memory and return its fused events and diagnostic details."""
        raw = _validate_tracks(tracks)
        _check_scene(raw, scene_id)
        projection = EventProjection(
            calibration.measurement_first_plane_um, calibration.event_origin_um, blend_xy=True
        )
        projection.offset_um(units)
        # Reject an unavailable device before running the smoothing search.
        tree_accelerator(tree_device)
        backend = "native" if str(tree_device) == "native" else "numpy"
        before = perf_counter()
        smooth, smoothing = smooth_tracks(
            raw, SmoothingOptions(selection=selection), progress, backend=backend, cpu_threads=cpu_threads
        )
        smoothing.update(backend=backend, elapsed_seconds=perf_counter() - before)
        options = dict(scene_id=scene_id, units=units, tree_device=tree_device, cpu_threads=cpu_threads)
        base, trajectory = self.trajectory.predict(
            smooth,
            candidate_tracks=raw,
            projection=projection,
            stable_depth_features=stable_depth_features,
            progress=progress,
            **options,
        )
        del smooth
        children, audit = self.triplets.predict(raw, calibration=calibration, blend_velocity=True, **options)
        before = perf_counter()
        events, fusion = combine_triplets(
            base,
            children,
            scene_id=scene_id,
            units=units,
            calibration=calibration,
            base_weight=0.2,
            keep_alternatives=keep_alternatives,
        )
        fusion.update(compute_seconds=perf_counter() - before, keep_alternatives=keep_alternatives)
        audit.update(
            smoothing=smoothing,
            trajectory=trajectory,
            fusion=fusion,
            cpu_threads=cpu_threads,
            tree_device=str(tree_device),
        )
        return events, audit


def infer_combined(
    tracks,
    models,
    output,
    *,
    scene_id,
    calibration: DepthCalibration,
    units=Units(),
    cpu_threads=4,
    tree_device="cpu",
    selection="auto",
    keep_alternatives=False,
    stable_depth_features=False,
    compact=False,
    progress=None,
    normalization=None,
):
    """Write only the final run. Models may be a directory or an existing CombinedDetector."""
    start = perf_counter()
    output = _triplet_output(output)
    detector = models if isinstance(models, CombinedDetector) else CombinedDetector(models)
    raw, unchanged, raw_hash = read_detector_input(tracks, normalization=normalization, compact=compact)
    events, audit = detector.predict(
        raw,
        scene_id=scene_id,
        calibration=calibration,
        units=units,
        cpu_threads=cpu_threads,
        tree_device=tree_device,
        selection=selection,
        keep_alternatives=keep_alternatives,
        stable_depth_features=stable_depth_features,
        progress=progress,
    )
    audit["trajectory"]["candidate_tracks_sha256"] = raw_hash
    return _write_triplet_run(
        events,
        audit,
        output,
        detector=detector.triplets,
        raw=raw,
        unchanged=unchanged,
        raw_hash=raw_hash,
        scene_id=scene_id,
        units=units,
        calibration=calibration,
        compact=compact,
        start=start,
        normalization=normalization,
    )
