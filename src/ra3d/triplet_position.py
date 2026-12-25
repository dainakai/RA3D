"""Localize a retained child from the original observation and four motion estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core.windows import median
from .config import GEOMETRY_COLUMNS
from .io import require_columns
from .triplet_motion import SPANS

_Z_LIMIT = 250.0
_XY_LIMIT = 25.0


def position_rows(events, children):
    keys = ["candidate_frame", "child_track_id"]
    lookup = pd.MultiIndex.from_frame(children[keys])
    rows = lookup.get_indexer(pd.MultiIndex.from_frame(events[keys]))
    if (rows < 0).any():
        raise ValueError("Missing motion fits for selected triplets")
    return rows


def refine_positions(events, children, fits, calibration, units, *, rows=None):
    """Use the measured point as a fifth vote, requiring independent support on both sides.

    Each fit holds the incoming volume center and outgoing child extrapolated
    to each candidate frame. Scoring and suppression have already finished.
    """
    if rows is None:
        rows = position_rows(events, children)
    if len(fits) != len(SPANS):
        raise ValueError("Missing motion fits for selected triplets")
    # Keep the original observation in the calibrated event coordinate system.
    measured = events[GEOMETRY_COLUMNS].to_numpy(float)
    paths = np.stack([pair[rows] for window in fits for pair in window], axis=1)
    paths[:, :, 2] += calibration.offset_um(units)
    votes = np.concatenate([paths, measured[:, None, :]], axis=1)
    center = np.column_stack([median(axis, np.isfinite(axis)) for axis in np.moveaxis(votes, 2, 0)])
    residual = paths - center[:, None, :]

    def both(mask):
        # Alternating parent and child paths. The observed point cannot supply either vote.
        return mask[:, ::2].any(axis=1) & mask[:, 1::2].any(axis=1)

    z = both(abs(residual[:, :, 2]) <= _Z_LIMIT)
    xy = both(np.linalg.norm(residual[:, :, :2], axis=2) <= _XY_LIMIT)
    position = measured.copy()
    position[z, 2] = center[z, 2]
    position[xy, :2] += 0.5 * (center[xy, :2] - measured[xy, :2])
    result = events.copy()
    for key in GEOMETRY_COLUMNS:
        result["child_" + key] = events[key]
    result[GEOMETRY_COLUMNS] = position
    result["triplet_refined_z"] = z
    result["triplet_refined_xy"] = xy
    require_columns(result, GEOMETRY_COLUMNS, name="refined triplets", finite=True)
    return result, dict(
        windows=[list(s) for s in SPANS],
        z_tolerance_um=_Z_LIMIT,
        xy_tolerance_um=_XY_LIMIT,
        z_supported=int(z.sum()),
        xy_blended=int(xy.sum()),
    )
