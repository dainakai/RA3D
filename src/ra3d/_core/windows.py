"""Bounded-memory lookups on sparse, frame-indexed trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..io import require_columns, require_integer, require_unique


class TrackIndex:
    """Map (track, frame) requests to rows, keeping non-contiguous IDs and gaps."""

    def __init__(self, tracks: pd.DataFrame):
        require_integer(tracks, ["track_id", "frame"], name="tracks")
        require_unique(tracks, ["track_id", "frame"], name="tracks")
        require_columns(tracks, ["x", "y", "z", "diameter_px"], name="tracks", finite=True)
        if tracks.empty or (tracks.diameter_px <= 0).any():
            raise ValueError("Expected observations with positive particle diameters")
        ordered = tracks.sort_values(["track_id", "frame"], kind="stable")
        self.frames = ordered.frame.to_numpy(np.int64)
        ids = ordered.track_id.to_numpy(np.int64)
        self.ids, self.starts, self.sizes = np.unique(ids, return_index=True, return_counts=True)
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

    def find(self, ids):
        groups = np.searchsorted(self.ids, ids)
        if (groups == len(self.ids)).any() or (self.ids[groups] != ids).any():
            raise ValueError("Candidate refers to a missing trajectory")
        return groups

    def lower_bound(self, groups, frames):
        """First row at or after a time, possibly one past this track."""
        offset = np.clip(frames - self._first, 0, self._span)
        return np.searchsorted(self._keys, groups * self._span + offset)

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
            if key in self._ordered:
                v[:, i] = self._ordered[key].to_numpy(float)
                replace = np.logical_or.reduceat(~np.isfinite(v[:, i]), self.starts)[self.groups]
            else:
                replace = np.ones(len(ix), dtype=bool)
            v[replace, i] = (self.points[right[replace], i] - self.points[left[replace], i]) / dt[replace]
        return v


def median(values, valid):
    """Median of the valid entries in each short row. Empty rows return NaN."""
    n = valid.sum(axis=1)
    ordered = np.sort(np.where(valid, values, np.nan), axis=1)
    rows = np.arange(len(n))
    return (ordered[rows, (n - 1) // 2] + ordered[rows, n // 2]) / 2
