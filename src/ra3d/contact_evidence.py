"""Raw observations for inspecting a proposed merger without changing its score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ._core.windows import TrackIndex
from .config import Units
from .extended_motion import _line_fit
from .io import read_table, require_columns, require_integer, require_unique, sha256, write_json, write_table
from .tracks import read_tracks

_TRIPLET = ["small_parent_track_id", "large_parent_track_id", "child_track_id"]
_PAIR = ["vanished_track_id", "survivor_track_id"]
_SEARCH = np.array([25.0, 700.0, 1500.0, 1800.0])


def _roles(events, method):
    """Resolve the observed IDs, preserving nullable int64 even for mixed sources."""
    if method not in {"triplets", "trajectory", "combined"}:
        raise ValueError("Expected a triplets, trajectory or combined run")
    use_triplet = np.zeros(len(events), dtype=bool)
    if method != "trajectory":
        require_columns(events, _TRIPLET, name="predictions")
        observed = events[_TRIPLET].notna()
        use_triplet = observed.all(axis=1).to_numpy()
        if (use_triplet != observed.any(axis=1)).any() or (method == "triplets" and not use_triplet.all()):
            raise ValueError("Expected both parent and child IDs together")
    roles = np.empty((3, len(events)), dtype=np.int64)
    for mask, keys in ((use_triplet, _TRIPLET), (~use_triplet, [*_PAIR, _PAIR[1]])):
        if not mask.any():
            continue
        rows = events.loc[mask]
        require_integer(rows, list(dict.fromkeys(keys)), name="predictions")
        for slot, name in enumerate(keys):
            roles[slot, mask] = rows[name].to_numpy(np.int64)
    if (roles[0] == roles[1]).any():
        raise ValueError("Two distinct incoming tracks are required")
    return roles, use_triplet


class _Starts:
    """Index short fits at actual track starts, excluding isolated detections."""

    def __init__(self, index, scale):
        groups = np.flatnonzero(index.sizes >= 3)
        first = index.frames[index.starts[groups]]
        info = {}
        xyz, velocity, diameter = _line_fit(index, groups, first, 0, 9, scale, "r", info)
        keep = (info["r_count"] >= 3) & np.isfinite(xyz).all(axis=1) & np.isfinite(velocity).all(axis=1)
        self.groups = groups[keep]
        self.first = first[keep]
        self.xyz = xyz[keep]
        self.velocity = velocity[keep]
        self.diameter = diameter[keep]
        self.tree = cKDTree(np.column_stack([self.first, self.xyz]) / _SEARCH)

    def closest(self, index, groups, frame, fit, prefix, data):
        """Compare each start with the parent extrapolated to that start's actual time."""
        xyz, velocity, diameter = fit
        predicted = xyz + velocity * 18.0
        valid = np.isfinite(predicted).all(axis=1)
        rows = np.flatnonzero(valid)
        queries = np.column_stack([frame[rows] + 18, predicted[rows]]) / _SEARCH
        neighbours = self.tree.query_ball_point(queries, 1.0, p=np.inf, return_sorted=True)
        i = np.repeat(rows, [len(row) for row in neighbours])
        j = np.concatenate(neighbours).astype(int) if len(i) else np.empty(0, np.int64)
        dt = self.first[j] - frame[i]
        keep = (dt >= -4) & (dt <= 40)
        for group in groups:
            keep &= self.groups[j] != group[i]
        dt, i, j = dt[keep], i[keep], j[keep]
        delta = self.xyz[j] - xyz[i] - dt[:, None] * velocity[i]
        xy = np.hypot(delta[:, 0], delta[:, 1])
        z = abs(delta[:, 2])
        size = abs(self.diameter[j] - diameter[i])
        dv = self.velocity[j] - velocity[i]
        speed = np.hypot(dv[:, 0], dv[:, 1])
        # Empirical scales in micrometres and micrometres/frame. This distance
        # orders alternatives within a bounded search, without a probability model.
        spatial = (xy / (14.0 + 0.8 * abs(dt))) ** 2 + (z / (95.0 + 5.0 * abs(dt))) ** 2 + (size / 9.0) ** 2
        motion = spatial + (speed / 3.5) ** 2 + (dv[:, 2] / 65.0) ** 2
        order = np.argsort(motion, kind="stable")
        best = order[np.unique(i[order], return_index=True)[1]]
        found = i[best]
        ids = pd.array(np.zeros(len(frame), dtype=np.int64), dtype="Int64")
        ids[:] = pd.NA
        ids[found] = index.ids[self.groups[j[best]]]
        data[prefix + "_alternate_id"] = ids
        for name, values in (
            ("lag_frames", dt),
            ("xy_um", xy),
            ("z_um", z),
            ("diameter_delta_um", size),
            ("speed_delta_xy_um_per_frame", speed),
            ("distance", np.sqrt(motion)),
        ):
            result = np.full(len(frame), np.nan)
            result[found] = values[best]
            data[prefix + "_alternate_" + name] = result


def _block(index, starts, frame, groups, scale):
    a, b, c = groups
    fits = {}
    first = _line_fit(index, a, frame, -29, -4, scale, "a", fits)
    second = _line_fit(index, b, frame, -29, -4, scale, "b", fits)
    child = _line_fit(index, c, frame, 4, 29, scale, "c", fits)
    data = {}
    for name in "abc":
        data[name + "_observations"] = fits[name + "_count"]
        data[name + "_diameter_um"] = fits[name + "_diameter"]
    da, db, dc = first[2], second[2], child[2]
    expected = np.cbrt(da**3 + db**3)
    data["expected_diameter_um"] = expected
    data["diameter_residual_um"] = dc - expected
    data["growth_um"] = dc - np.maximum(da, db)
    relative = first[0] - second[0]
    fraction = (da**3 / (da**3 + db**3))[:, None]
    center = second[0] + fraction * relative
    speed = second[1] + fraction * (first[1] - second[1])
    for label, value in (
        ("parent_separation", relative),
        ("center_error", child[0] - center),
        ("velocity_error", child[1] - speed),
    ):
        unit = "_um_per_frame" if label == "velocity_error" else "_um"
        data[label + "_xy" + unit] = np.hypot(value[:, 0], value[:, 1])
        data[label + "_z" + unit] = abs(value[:, 2])
    times = frame[:, None] + np.arange(-14, 0)

    def visible(group):
        rows = index.lower_bound(group[:, None], times)
        return index.frames[np.minimum(rows, index.ends[group, None])] == times

    left, right = visible(a), visible(b)
    data["both_visible_frames"] = (left & right).sum(axis=1)
    data["either_visible_frames"] = (left | right).sum(axis=1)
    only_a, only_b = left & ~right, right & ~left
    data["alternating_frames"] = ((only_a[:, 1:] & only_b[:, :-1]) | (only_b[:, 1:] & only_a[:, :-1])).sum(
        axis=1
    )
    for label, fit in (("a", first), ("b", second)):
        starts.closest(index, groups, frame, fit, label, data)
    return pd.DataFrame(data)


def contact_evidence(tracks, events, *, method, units=Units()):
    """Inspect one recording. Rows keep the supplied candidate order and scores."""
    require_unique(events, ["candidate_id"], name="predictions")
    require_integer(events, ["candidate_frame"], name="predictions")
    require_columns(events, ["score"], name="predictions", finite=True)
    if events.candidate_id.isna().any() or not events.score.between(0, 1).all():
        raise ValueError("Expected candidate IDs and scores in [0, 1]")
    roles, triplet = _roles(events, method)
    index = TrackIndex(tracks)
    groups = index.find(roles)
    scale = np.array([units.pixel_pitch_um, units.pixel_pitch_um, units.slice_spacing_um])
    starts = _Starts(index, scale)
    columns = ["candidate_id", "candidate_frame", "score"]
    result = (
        events[[*columns, *(k for k in ("review_rank", "scene_id", "synth_seed") if k in events)]]
        .reset_index(drop=True)
        .copy()
    )
    result["source"] = np.where(triplet, "triplet", "trajectory")
    result["a_track_id"], result["b_track_id"], result["c_track_id"] = roles
    frame = events.candidate_frame.to_numpy(np.int64)
    parts = [
        _block(index, starts, frame[i : i + 1024], groups[:, i : i + 1024], scale)
        for i in range(0, max(len(events), 1), 1024)
    ]
    return pd.concat([result, pd.concat(parts, ignore_index=True)], axis=1)


def inspect_contacts(run, tracks, output, *, min_score=0.0):
    """Check a run against the original linked file before writing a separate audit."""
    root, path, out = Path(run), Path(tracks), Path(output)
    if out.exists():
        raise FileExistsError("Choose a new output directory for contact inspection")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be in [0, 1]")
    record = json.loads((root / "run.json").read_text())
    method = record.get("method")
    if method not in {"trajectory", "triplets", "combined"}:
        raise ValueError("Expected a triplets, trajectory or combined run")
    if "scene_id" not in record or not isinstance(record.get("units"), dict):
        raise ValueError("Missing scene ID or acquisition units in run.json")
    if "normalization" in record:
        from .physical_tracks import units_from_run

        units = units_from_run(record)
    else:
        if set(record["units"]) != set(vars(Units())):
            raise ValueError("Missing scene ID or acquisition units in run.json")
        units = Units(**record["units"])
    field = "candidate_tracks_sha256" if method == "trajectory" else "input_tracks_sha256"
    if not path.is_file() or not record.get(field) or sha256(path) != record[field]:
        raise ValueError("Expected the same raw candidate track file recorded by the run")
    table = root / "predictions.parquet"
    digest = sha256(table)
    legacy = method == "trajectory" and "predictions_sha256" not in record
    if not legacy and record.get("predictions_sha256") != digest:
        raise ValueError("Prediction checksum differs from the run")
    events = read_table(table)
    if len(events) != record.get("rows"):
        raise ValueError("Prediction count differs from the run")
    scenes = [k for k in ("scene_id", "synth_seed") if k in events]
    if len(events) and (
        not scenes
        or any(events[k].isna().any() or not events[k].eq(record.get("scene_id")).all() for k in scenes)
    ):
        raise ValueError("Expected one scene matching the run")
    require_columns(events, ["score"], name="predictions", finite=True)
    if not events.score.between(0, 1).all():
        raise ValueError("Expected scores in [0, 1]")
    result = contact_evidence(
        read_tracks(path), events[events.score >= min_score], method=method, units=units
    )
    out.mkdir(parents=True, exist_ok=False)
    dest = write_table(result, out / "contacts.parquet")
    write_table(result, out / "contacts.csv")
    report = dict(
        method=method,
        scene_id=record["scene_id"],
        units=record["units"],
        rows=len(result),
        input_rows=len(events),
        min_score=min_score,
        run_sha256=sha256(root / "run.json"),
        tracks_sha256=record[field],
        predictions_sha256=digest,
        verified_predictions="predictions_sha256" in record,
        contacts_sha256=sha256(dest),
        output=str(out),
    )
    write_json(report, out / "inspection.json")
    return report
