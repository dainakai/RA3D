"""Batched implementation of the frozen vanish/survive geometry and diagnostics."""

from __future__ import annotations

from itertools import chain

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .windows import TrackIndex, median


def _hits(index, positions, velocities, args, *, native_workers=0):
    """Query each frame once while retaining the scalar tree's traversal order."""
    frames = index.frames
    ends = frames[index.ends]
    vanished = np.flatnonzero(
        (index.sizes >= args.min_vanished_len) & (ends < frames.max() - args.max_final_frame_gap)
    )
    offsets = np.arange(-args.pre_window, args.post_window + 1)
    scale = np.array([args.xy_gate_um, args.xy_gate_um, args.z_gate_um])
    last = index.ends[vanished]
    pairs = None
    if native_workers:
        from ..native_cpu import frame_hits

        pairs = frame_hits(frames, positions, velocities, last, offsets, scale, native_workers)
    if pairs is None:
        pairs = _tree_hits(frames, positions, velocities, last, offsets, scale)
    if pairs is None or not len(pairs[0]):
        return None
    tracks, rows = pairs
    v = vanished[tracks]
    s = index.groups[rows]
    keep = (
        (v != s)
        & (index.sizes[s] >= args.min_survivor_len)
        & (frames[index.starts[s]] <= ends[v])
        & (ends[s] - ends[v] >= args.min_post_frames)
    )
    return v[keep], rows[keep]


def _tree_hits(frames, positions, velocities, last, offsets, scale):
    q = (frames[last, None] + offsets).ravel()
    order = np.argsort(q, kind="stable")
    times, start, size = np.unique(q[order], return_index=True, return_counts=True)
    rows = np.argsort(frames, kind="stable")
    ordered = frames[rows]
    left, right = (np.searchsorted(ordered, times, side=x) for x in ("left", "right"))
    queries, observations = [], []
    # Batch the small coordinate transforms, but keep the original tree and traversal for each frame.
    for first in range(0, len(times), 256):
        stop = min(first + 256, len(times))
        base = start[first]
        selected = order[base : start[stop - 1] + size[stop - 1]]
        end = last[selected // len(offsets)]
        guess = (positions[end] + velocities[end] * offsets[selected % len(offsets), None]) / scale
        origin = left[first]
        points = positions[rows[origin : right[stop - 1]]] / scale
        for i in range(first, stop):
            lo, hi = left[i], right[i]
            if lo == hi:
                continue
            k, n = start[i], size[i]
            tree = cKDTree(points[lo - origin : hi - origin])
            hits = tree.query_ball_point(guess[k - base : k - base + n], 1.0, return_sorted=False)
            counts = np.fromiter(map(len, hits), dtype=np.int64, count=n)
            total = int(counts.sum())
            if total:
                queries.append(np.repeat(order[k : k + n], counts))
                local = np.fromiter(chain.from_iterable(hits), dtype=np.int64, count=total)
                observations.append(rows[lo:hi][local])
    if not queries:
        return None
    query = np.concatenate(queries)
    order = np.argsort(query, kind="stable")
    return query[order] // len(offsets), np.concatenate(observations)[order]


def _changes(index, velocities, groups, end):
    """Compute each survivor/end-frame median window only once, including gaps."""
    survivor, frame, inverse = index.unique_windows(groups, end)

    def values(first, last):
        rows, valid = index.window(survivor, frame, first, last)
        diameter = median(index.diameter[rows], valid)
        velocity = np.stack([median(velocities[rows, i], valid) for i in range(3)], axis=1)
        return diameter, velocity

    before_d, before_v = values(-8, -2)
    after_d, after_v = values(2, 8)
    diameter = after_d - before_d
    speed = np.sqrt(np.sum((after_v - before_v) ** 2, axis=1))
    score = np.clip(np.nan_to_num(diameter / 2), 0, 1) + 0.5 * np.clip(np.nan_to_num(speed / 2), 0, 1)
    return score[inverse], diameter[inverse], speed[inverse]


def candidate_pool(table, args, max_slack_um, *, diagnostics=True, native_workers=0):
    index = TrackIndex(table)
    raw_velocity = index.velocities()
    scale = np.array([args.dx_um, args.dx_um, args.dz_um])
    positions = index.points * scale
    velocities = raw_velocity * scale
    hits = _hits(index, positions, velocities, args, native_workers=native_workers)
    if hits is None or not len(hits[0]):
        return pd.DataFrame()
    v, rows = hits
    end = index.ends[v]
    dt = index.frames[rows] - index.frames[end]
    pv = positions[end] + velocities[end] * dt[:, None]
    ps = positions[rows]
    delta = pv - ps
    dx, dy, dz = delta.T
    eff = np.sqrt(dx**2 + dy**2 + (args.z_score_weight * dz) ** 2)
    dv, ds = index.diameter[end] * args.dx_um, index.diameter[rows] * args.dx_um
    radius = 0.5 * (dv + ds)
    keep = np.flatnonzero(eff - radius <= max_slack_um)
    if not len(keep):
        return pd.DataFrame()
    if len(keep) < len(rows):
        v, rows, end, dt, pv, ps, delta, eff, dv, ds, radius = (
            a[keep] for a in (v, rows, end, dt, pv, ps, delta, eff, dv, ds, radius)
        )
    s = index.groups[rows]
    end_frame = index.frames[end]
    change, d_diam, d_speed = _changes(index, raw_velocity, s, end_frame)
    # Use inner products to preserve the original sign convention for closing speed.
    speed = velocities[end] - velocities[rows]
    distance = np.sqrt((delta[:, None, :] @ delta[:, :, None]).ravel())
    dot = (delta[:, None, :] @ speed[:, :, None]).ravel()
    closing = np.divide(-dot, distance, out=np.zeros_like(dot), where=distance > 1e-9)
    gap = -delta[:, 1]
    forward = (gap > 0) & (speed[:, 1] > 0)
    backward = (gap < 0) & (speed[:, 1] < 0)
    y_speed = np.where(forward | backward, abs(speed[:, 1]), 0.0)
    catch = np.divide(abs(gap), y_speed, out=np.full_like(gap, np.inf), where=y_speed > 1e-9)
    margin = max(args.boundary_margin_px, 1.0)
    ends = index.points[index.ends]
    if hasattr(args, "field_bounds"):
        lower, upper = args.field_bounds
        edges = np.minimum(ends - lower, upper - ends)
    else:
        edges = np.minimum(ends, args.datlen - ends)
    boundary = np.clip(1 - np.minimum(edges[:, :2].min(axis=1), 2 * edges[:, 2]) / margin, 0, 1)
    wv, ws = dv**3, ds**3
    centroid = (pv * wv[:, None] + ps * ws[:, None]) / (wv + ws)[:, None]
    # Preserve the diagnostic columns and their order for training and the paper pipeline.
    coordinates, closing_rate, chase = {}, {}, {}
    if diagnostics:
        coordinates = {
            "vanished_x_um": pv[:, 0],
            "vanished_y_um": pv[:, 1],
            "vanished_z_um": pv[:, 2],
            "survivor_x_um": ps[:, 0],
            "survivor_y_um": ps[:, 1],
            "survivor_z_um": ps[:, 2],
        }
        closing_rate["closing_speed_um_s"] = closing * args.fps
        chase["vertical_chase_label"] = np.select(
            [forward, backward], ["vanished_chases_survivor", "survivor_chases_vanished"], default="none"
        )
    return pd.DataFrame(
        {
            "vanished_track_id": index.ids[v],
            "survivor_track_id": index.ids[s],
            "candidate_frame": index.frames[rows],
            "vanished_end_frame": end_frame,
            "time_offset_frame": dt,
            "x_um": centroid[:, 0],
            "y_um": centroid[:, 1],
            "z_um": centroid[:, 2],
            **coordinates,
            "xy_dist_um": np.hypot(delta[:, 0], delta[:, 1]),
            "z_dist_um": abs(delta[:, 2]),
            "closest_distance_um": distance,
            "effective_distance_um": eff,
            "radius_sum_um": radius,
            "distance_margin_um": distance - radius,
            "effective_margin_um": eff - radius,
            "vanished_diameter_um": dv,
            "survivor_diameter_um": ds,
            **closing_rate,
            "closing_speed_um_frame": closing,
            "post_survival_frames": index.frames[index.ends[s]] - end_frame,
            "pre_overlap_frames": end_frame
            - np.maximum(index.frames[index.starts[v]], index.frames[index.starts[s]]),
            "boundary_exit_score": boundary[v],
            "survivor_change_score": change,
            "survivor_delta_diameter_px": d_diam,
            "survivor_delta_speed_px_frame": d_speed,
            **chase,
            "vertical_y_gap_um": gap,
            "vertical_closing_um_frame": y_speed,
            "vertical_time_to_catch_frame": catch,
            "vertical_penalty": np.minimum(1, catch / max(args.vertical_catch_window, 1.0)),
        },
        # The compact screen owns its arrays. Consolidating them here duplicates
        # the whole candidate pool before we have discarded a single weak row.
        copy=diagnostics,
    )
