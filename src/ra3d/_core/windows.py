"""Bounded-memory lookups on sparse, frame-indexed trajectories."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..io import require_columns, require_integer, require_unique


def ordered_blocks(function, starts, workers):
    """Run independent trajectory windows in order, with at most four blocks in flight."""
    if workers <= 1 or len(starts) <= 1:
        yield from map(function, starts)
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(starts), 4)) as pool:
        yield from pool.map(function, starts)


def ordered_observations(tracks):
    """Validate observation keys and keep already ordered physical rows in place."""
    keys = ["track_id", "frame"]
    require_integer(tracks, keys, name="tracks")
    ids = tracks.track_id.to_numpy()
    frames = tracks.frame.to_numpy()
    if ids.dtype.kind in "iuf" and frames.dtype.kind in "iuf":
        # Strict lexicographic increase also establishes uniqueness. Direct
        # comparisons avoid unsigned wraparound when the next track starts.
        if np.all((ids[1:] > ids[:-1]) | ((ids[1:] == ids[:-1]) & (frames[1:] > frames[:-1]))):
            return tracks
    require_unique(tracks, keys, name="tracks")
    return tracks.sort_values(keys, kind="stable")


class TrackIndex:
    """Map (track, frame) requests to rows, keeping non-contiguous IDs and gaps."""

    def __init__(self, tracks: pd.DataFrame, *, native_motion=False):
        ordered = ordered_observations(tracks)
        require_columns(tracks, ["x", "y", "z", "diameter_px"], name="tracks", finite=True)
        if tracks.empty or (tracks.diameter_px <= 0).any():
            raise ValueError("Expected observations with positive particle diameters")
        self.frames = ordered.frame.to_numpy(np.int64)
        ids = ordered.track_id.to_numpy(np.int64)
        self.starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        self.ids = ids[self.starts]
        self.sizes = np.diff(np.r_[self.starts, len(ids)])
        self.groups = np.repeat(np.arange(len(self.ids)), self.sizes)
        self.ends = self.starts + self.sizes - 1
        self.points = ordered[["x", "y", "z"]].to_numpy(float)
        self.diameter = ordered.diameter_px.to_numpy(float)
        self._ordered = ordered
        # The stride only depends on the frame span, not on the magnitude of track IDs.
        self._first = int(self.frames.min())
        self._span = int(self.frames.max()) - self._first + 1
        if self._span * len(self.ids) >= np.iinfo(np.int64).max:
            raise ValueError("Frame range too large for indexed trajectory windows")
        self._keys = self.groups * self._span + (self.frames - self._first)
        self.motion_fit = None
        if native_motion:
            from ..native_cpu import motion_fitter

            self.motion_fit = motion_fitter(self)

    def find(self, ids):
        groups = np.searchsorted(self.ids, ids)
        if (groups == len(self.ids)).any() or (self.ids[groups] != ids).any():
            raise ValueError("Candidate refers to a missing trajectory")
        return groups

    def lower_bound(self, groups, frames):
        """First row at or after a time, possibly one past this track."""
        offset = np.clip(frames - self._first, 0, self._span)
        return np.searchsorted(self._keys, groups * self._span + offset)

    def unique_windows(self, groups, frames):
        """Deduplicate (group, time) pairs inside this recording without sorting records."""
        if np.any(frames < self._first) or np.any(frames >= self._first + self._span):
            raise ValueError("Window centers must lie within this recording")
        # Use the same checked stride as lower_bound. A single integer sort
        # preserves lexicographic order and handles absent frame observations.
        keys = groups * self._span + (frames - self._first)
        unique, inverse = np.unique(keys, return_inverse=True)
        group, offset = np.divmod(unique, self._span)
        return group, offset + self._first, inverse.ravel()

    def window(self, groups, frames, start, stop):
        """Rows in an inclusive relative window, with a validity mask for padding."""
        low = frames + start
        ix = self.lower_bound(groups, low)[:, None] + np.arange(stop - start + 1)
        valid = ix <= self.ends[groups, None]
        ix = np.minimum(ix, self.ends[groups, None])
        return ix, valid & (self.frames[ix] <= frames[:, None] + stop)

    def velocities(self):
        """Use the original per-track central differences if any component is missing."""
        ix = np.arange(len(self.frames))
        left = np.maximum(ix - 1, self.starts[self.groups])
        right = np.minimum(ix + 1, self.ends[self.groups])
        dt = np.maximum(1, self.frames[right] - self.frames[left])
        v = np.empty_like(self.points)
        for i, key in enumerate(("vx", "vy", "vz")):
            if key not in self._ordered:
                v[:, i] = (self.points[right, i] - self.points[left, i]) / dt
                continue
            v[:, i] = self._ordered[key].to_numpy(float)
            replace = np.logical_or.reduceat(~np.isfinite(v[:, i]), self.starts)[self.groups]
            if replace.any():
                v[replace, i] = (self.points[right[replace], i] - self.points[left[replace], i]) / dt[replace]
        return v


def median(values, valid):
    """Median of the valid entries in each short row. Empty rows return NaN."""
    n = valid.sum(axis=1)
    ordered = np.sort(np.where(valid, values, np.nan), axis=1)
    rows = np.arange(len(n))
    return (ordered[rows, (n - 1) // 2] + ordered[rows, n // 2]) / 2
