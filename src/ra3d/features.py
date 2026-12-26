"""Candidate generation and full trajectory/image feature extraction."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .config import Units, GEOMETRY_COLUMNS, KEY_COLUMNS, STAGE1_FEATURES, STATIC_FEATURES, RAW_IMAGE_FEATURES
from .io import require_columns, require_integer, require_unique
from ._core.batch_candidates import candidate_pool
from ._core.batch_features import trajectory_features
from ._core.features import add_derived_features, finite_series
from ._core.feature_primitives import make_dark_mask
from ._core.track_images import TrackPoint, finite_float, crop_with_mean_padding, normalize_crop
from ._core.components import point_hit, component_area

if TYPE_CHECKING:
    from .acquisition import Reconstructor


def validate_candidates(table: pd.DataFrame):
    require_integer(table, KEY_COLUMNS, name="candidates")
    require_unique(table, KEY_COLUMNS, name="candidates")
    require_columns(table, ["x_um", "y_um", "z_um"], name="candidates", finite=True)
    if table.vanished_track_id.eq(table.survivor_track_id).any():
        raise ValueError("A candidate must contain two different trajectories")


def generate_candidates(
    tracks: pd.DataFrame, units: Units = Units(), *, screen_only=False, native_workers=0
) -> pd.DataFrame:
    """Use the same geometry with optional omission of diagnostics during trajectory inference."""
    rows = candidate_pool(
        tracks,
        units.candidate_parameters(),
        max_slack_um=2000.0,
        diagnostics=not screen_only,
        native_workers=native_workers if screen_only else 0,
    )
    screen_columns = KEY_COLUMNS + GEOMETRY_COLUMNS + ["vanished_end_frame"] + STAGE1_FEATURES
    if rows.empty:
        return pd.DataFrame(
            columns=screen_columns if screen_only else KEY_COLUMNS + GEOMETRY_COLUMNS + STAGE1_FEATURES
        )
    if screen_only:
        # Only these three derived features enter the first classifier. Avoid
        # copying all rows to compute flags that require later measurements.
        xy = finite_series(rows["xy_dist_um"]) / 400.0
        z = finite_series(rows["z_dist_um"]) / 6000.0
        rows["xy_gate_ratio_400"] = xy
        rows["z_gate_ratio_6000"] = z
        rows["xy_z_gate_value_400_6000"] = xy**2 + z**2
        validate_candidates(rows)
        return rows[screen_columns]
    result = add_derived_features(rows)
    validate_candidates(result)
    return result


def static_features(
    candidates: pd.DataFrame,
    tracks: pd.DataFrame,
    track_dir: Path | None = None,
    units: Units = Units(),
    progress=None,
    *,
    workers=1,
) -> pd.DataFrame:
    """Add 53 trajectory features; image columns remain unavailable."""
    validate_candidates(candidates)
    # track_dir remains accepted by older callers. The in-memory tracks are
    # the authoritative source for both diameter and kinematic measurements.
    extra = trajectory_features(candidates, tracks, units, progress, workers=workers)
    base = candidates.reset_index(drop=True).drop(columns=extra.columns, errors="ignore")
    result = pd.concat([base, extra], axis=1)
    result = add_derived_features(result, copy=False)
    require_columns(result, STATIC_FEATURES)
    return result


def _candidate_crops(reconstructor, frame, z, group):
    """Request each integer crop center once at this depth, with a dense fallback."""
    centers = list(dict.fromkeys((round(c.x), round(c.y)) for _, c, _ in group))
    interior = getattr(reconstructor, "interior_crops", None)
    if interior is not None:
        cropped = interior(frame, z, centers, 128)
        if cropped is not None:
            return cropped
    full = reconstructor.intensity(frame, z)
    padding_mean = float(full.mean())
    return {(x, y): crop_with_mean_padding(full, x, y, 128, padding_mean=padding_mean) for x, y in centers}


def _measure_group(crops, group, counts, areas):
    """Accumulate one depth plane into the image measurements for this frame."""
    crop_cache = {}
    for key, (crop, x0, y0) in crops.items():
        _, labels = make_dark_mask(normalize_crop(crop), 30)
        crop_cache[key] = (labels, x0, y0)
    for index, center, points in group:
        labels, x0, y0 = crop_cache[(round(center.x), round(center.y))]
        hits = [point_hit(labels, p, x0, y0, observed=p is not None) for p in points]
        observed_same = hits[0] is not None and hits[1] is not None and hits[0].label == hits[1].label
        interpolated_same = hits[2] is not None and hits[3] is not None and hits[2].label == hits[3].label
        one_observed = (points[0] is None) ^ (points[1] is None)
        counts[index, 0] += 1
        counts[index, 2] += int(interpolated_same)
        counts[index, 3] += int(observed_same)
        counts[index, 4] += int(one_observed and interpolated_same)
        if interpolated_same:
            areas[index].append(component_area(labels, hits[2].label))


def _measured_frames(requests, reconstructor, counts, areas):
    """On CUDA, overlap CPU segmentation with propagation to the next depth."""
    overlap = getattr(reconstructor, "prefetch", False)
    reader = getattr(reconstructor, "_ordered_frames", iter)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ra3d-mask") if overlap else nullcontext()
    with pool as worker:
        for frame in reader(sorted(requests)):
            by_depth = defaultdict(list)
            for request in requests.pop(frame):
                by_depth[request[1].z].append(request)
            pending = None
            for z, group in by_depth.items():
                crops = _candidate_crops(reconstructor, frame, z, group)
                if worker is None or len(by_depth) == 1:
                    _measure_group(crops, group, counts, areas)
                else:
                    # Bound the queue to one job. Only this worker writes the
                    # accumulators, and a checkpoint always sees completed frames.
                    if pending is not None:
                        pending.result()
                    pending = worker.submit(_measure_group, crops, group, counts, areas)
            if pending is not None:
                pending.result()
            yield frame


def image_features(
    candidates: pd.DataFrame,
    tracks: pd.DataFrame,
    reconstructor: Reconstructor,
    *,
    progress=None,
    checkpoint=None,
    checkpoint_every=50,
    checkpoint_path: str | Path | None = None,
) -> pd.DataFrame:
    """Compute all 15 image features, sharing frame FFTs and depth reconstructions.

    Missing observations outside a trajectory are recorded as skipped frames.
    Missing image files and reconstruction errors fail instead of being converted to false measurements.
    """
    validate_candidates(candidates)
    work = candidates.reset_index(drop=True)
    track_arrays = {
        int(k): v[["frame", "x", "y", "z", "diameter_px"]].to_numpy(float)
        for k, v in tracks.groupby("track_id", sort=False)
    }

    @lru_cache(maxsize=262144)
    def point(track_id, frame, nearest=False):
        array = track_arrays[track_id]
        frames = array[:, 0]
        idx = int(np.searchsorted(frames, frame))
        if idx < len(frames) and frames[idx] == frame:
            return TrackPoint(*map(float, array[idx, 1:]))
        if not nearest or idx == 0 or idx == len(frames):
            return None
        a = (float(frame) - float(frames[idx - 1])) / (float(frames[idx]) - float(frames[idx - 1]))
        return TrackPoint(*map(float, array[idx - 1, 1:] + a * (array[idx, 1:] - array[idx - 1, 1:])))

    counts = np.zeros((len(work), 5), dtype=np.int16)
    areas = [[] for _ in range(len(work))]
    last_frame = -1
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint_path:
        relevant = [*KEY_COLUMNS, "vanished_diameter_um", "survivor_diameter_um"]
        relevant = [c for c in relevant if c in work]
        acq = reconstructor.acquisition
        fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(work[relevant], index=False).to_numpy().tobytes()
            + pd.util.hash_pandas_object(tracks, index=False).to_numpy().tobytes()
            + pd.util.hash_pandas_object(acq.frames, index=True).to_numpy().tobytes()
            + json.dumps(
                {
                    "units": vars(acq.units),
                    "wavelength": acq.wavelength_um,
                    "phase": acq.phase_distance_um,
                    "start": acq.reconstruction_start_um,
                    "padding": acq.padding_px,
                    "iterations": acq.phase_iterations,
                    "coefficients": acq.coefficients.tolist() if acq.coefficients is not None else None,
                    "mode": acq.mode,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if checkpoint_path.exists():
            with np.load(checkpoint_path, allow_pickle=False) as saved:
                if str(saved["fingerprint"]) != fingerprint:
                    raise ValueError("Image checkpoint inputs differ; choose a new checkpoint path")
                counts = saved["counts"]
                areas = [row[row > 0].tolist() for row in saved["areas"]]
                last_frame = int(saved["frame"])
            if progress:
                progress({"stage": "image_resume", "completed_through_frame": last_frame})

    def save_checkpoint(frame):
        if checkpoint:
            checkpoint(frame, counts, areas)
        if checkpoint_path:
            packed = np.zeros((len(work), 9), dtype=np.int32)
            for i, values in enumerate(areas):
                packed[i, : len(values)] = values
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint_path.with_suffix(".partial")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, frame=frame, counts=counts, areas=packed, fingerprint=fingerprint)
            temporary.replace(checkpoint_path)

    requests = defaultdict(list)
    for index, row in enumerate(work.itertuples(index=False)):
        vanished, survivor = int(row.vanished_track_id), int(row.survivor_track_id)
        frame = int(row.candidate_frame)
        remains = int(track_arrays[survivor][0, 0]) <= frame - 10
        vd = finite_float(getattr(row, "vanished_diameter_um", None))
        sd = finite_float(getattr(row, "survivor_diameter_um", None))
        for before in range(frame - 10, frame - 1):
            vp, sp = point(vanished, before, True), point(survivor, before, True)
            if remains and sp is not None:
                center = sp
            elif vp is None:
                center = sp
            elif sp is None:
                center = vp
            else:
                center = vp if (vd or vp.diameter_px) >= (sd or sp.diameter_px) else sp
            if center is None:
                if last_frame < 0:
                    counts[index, 1] += 1
                continue
            if before not in reconstructor.acquisition.frames.index:
                # Windows before acquisition starts are expected; holes inside it are errors.
                if (
                    before < reconstructor.acquisition.frames.index.min()
                    or before > reconstructor.acquisition.frames.index.max()
                ):
                    if last_frame < 0:
                        counts[index, 1] += 1
                    continue
                raise ValueError(f"Acquisition has an interior frame gap at {before}")
            if before <= last_frame:
                continue
            points = (point(vanished, before), point(survivor, before), vp, sp)
            requests[before].append((index, center, points))
        if progress and (index + 1) % 10000 == 0:
            progress({"stage": "image_requests", "rows": index + 1, "total": len(work)})
    for completed, frame in enumerate(_measured_frames(requests, reconstructor, counts, areas), start=1):
        if progress and (completed == 1 or completed % checkpoint_every == 0):
            progress(
                {
                    "stage": "image_features",
                    "frame": frame,
                    "completed_frames": completed,
                    "remaining_frames": len(requests),
                }
            )
        if completed % checkpoint_every == 0:
            save_checkpoint(frame)
    save_checkpoint(frame if "completed" in locals() else last_frame)
    result = work.drop(columns=RAW_IMAGE_FEATURES, errors="ignore").copy()
    result["rendered_pre_frames"] = counts[:, 0]
    result["skipped_pre_frames"] = counts[:, 1]
    result["pre_same_interp_count"] = counts[:, 2]
    result["pre_same_interp_fraction"] = np.divide(
        counts[:, 2], counts[:, 0], out=np.zeros(len(work)), where=counts[:, 0] > 0
    )
    result["pre_same_observed_count"] = counts[:, 3]
    result["pre_alternating_same_count"] = counts[:, 4]
    result["same_component_area_median_px"] = [float(np.median(v)) if v else 0.0 for v in areas]
    result["same_component_score"] = result.pre_same_interp_fraction
    for column, threshold in [("fragment_pre_full_v1", 9), ("fragment_pre8_v1", 8), ("fragment_pre7_v1", 7)]:
        result[column] = counts[:, 2] >= threshold
    result["image_features_computed"] = True
    if not np.equal(counts[:, :2].sum(axis=1), 9).all():
        raise RuntimeError("Image window accounting failed")
    return add_derived_features(result)
