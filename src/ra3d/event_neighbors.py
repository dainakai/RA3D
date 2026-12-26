"""Exact event neighborhoods for validated single-scene tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core.matching import normalized_match_cost

_PAIR_BLOCK = 262_144


def _frame_intervals(events, truth, margin):
    """Find closed time windows with no rounding or overflow at large frame numbers."""
    a = pd.to_numeric(events).to_numpy()
    b = pd.to_numeric(truth).to_numpy()
    limit = np.iinfo(np.int64)
    margin = int(margin)
    if (
        a.dtype.kind in "iu"
        and b.dtype.kind in "iu"
        and int(a.min()) >= limit.min + margin
        and int(a.max()) <= limit.max - margin
        and int(b.max()) <= limit.max
    ):
        a = a.astype(np.int64, copy=False)
        b = b.astype(np.int64, copy=False)
    else:
        a = np.array([int(x) for x in a], dtype=object)
        b = np.array([int(x) for x in b], dtype=object)
    order = np.argsort(b, kind="stable")
    ordered = b[order]
    left = np.searchsorted(ordered, a - margin)
    right = np.searchsorted(ordered, a + margin, side="right")
    return order, left, right


def event_neighbors(
    events: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    frame_tolerance: int,
    xy_tolerance_um: float,
    z_tolerance_um: float,
) -> dict[int, list[int]]:
    """Return eligible truth row numbers in normalized cost and then row order."""
    if events.empty or truth.empty:
        return {}
    order, left, right = _frame_intervals(events.candidate_frame, truth.frame, frame_tolerance)
    ends = np.cumsum(right - left)
    x, y, z = (pd.to_numeric(events[f"{d}_um"]).to_numpy(float) for d in "xyz")
    tx, ty, tz = (pd.to_numeric(truth[f"{d}_um"]).to_numpy(float) for d in "xyz")
    # Each candidate owns a slice of the flattened time-compatible pairs.
    # Map slices back to source rows in bounded blocks before testing space.
    pairs = []
    for first in range(0, int(ends[-1]), _PAIR_BLOCK):
        pos = np.arange(first, min(first + _PAIR_BLOCK, int(ends[-1])))
        i = np.searchsorted(ends, pos, side="right")
        j = order[right[i] - (ends[i] - pos)]
        use = (np.hypot(x[i] - tx[j], y[i] - ty[j]) <= xy_tolerance_um) & (
            abs(z[i] - tz[j]) <= z_tolerance_um
        )
        if use.any():
            pairs.append((i[use], j[use]))
    if not pairs:
        return {}
    i, j = (np.concatenate(part) for part in zip(*pairs, strict=True))
    costs = normalized_match_cost(
        events.candidate_frame.to_numpy(float)[i],
        x[i],
        y[i],
        z[i],
        truth.frame.to_numpy(float)[j],
        tx[j],
        ty[j],
        tz[j],
    )
    ranks = np.lexsort((j, costs, i))
    neighbors = {}
    for event, target in zip(i[ranks].tolist(), j[ranks].tolist(), strict=True):
        neighbors.setdefault(event, []).append(target)
    return neighbors
