"""Reproducible stress cases on linked observations, before candidate generation."""

from __future__ import annotations

import numpy as np

from ._core.windows import ordered_observations

CASES = ("clean", "missing", "broken", "xy", "z", "diameter", "all")
NOISE = dict(
    missing_probability=0.05,
    break_probability=0.02,
    xy_sd_px=0.2,
    z_sd_slices=1.0,
    diameter_relative_sd=0.02,
)
TRAIN_SEED = 8903
STRESS_SEED = 7501


def perturb_measurements(tracks, scene_id, case, *, seed):
    """Change only measured values or links. Keep the physical truth and source rows intact.

    For the same scene and seed the individual cases use exactly the same
    noise as their counterparts in the joint case. Fragment identifiers are
    local to this copy and cannot be joined to the original identity table.
    """
    if case not in CASES:
        raise ValueError(f"Unknown measurement perturbation {case}")
    columns = ["track_id", "frame", "x", "y", "z", "diameter_px"]
    table = ordered_observations(tracks)[columns].reset_index(drop=True).copy()
    n = len(table)
    if case == "clean" or not n:
        return table
    rng = np.random.default_rng(np.random.SeedSequence([int(scene_id) % (1 << 64), seed]))
    keep = rng.random(n) >= NOISE["missing_probability"]
    split = rng.random(n) < NOISE["break_probability"]
    xy = rng.normal(0.0, NOISE["xy_sd_px"], (n, 2))
    z = rng.normal(0.0, NOISE["z_sd_slices"], n)
    diameter = rng.normal(0.0, NOISE["diameter_relative_sd"], n)
    if case in ("broken", "all"):
        ids = table.track_id.to_numpy()
        starts = np.r_[True, ids[1:] != ids[:-1]]
        table["track_id"] = np.cumsum(starts | split, dtype=np.int64)
    if case in ("xy", "all"):
        table["x"] = table.x + xy[:, 0]
        table["y"] = table.y + xy[:, 1]
    if case in ("z", "all"):
        table["z"] = table.z + z
    if case in ("diameter", "all"):
        table["diameter_px"] = table.diameter_px * (1 + diameter)
    if case in ("missing", "all"):
        table = table.loc[keep].reset_index(drop=True)
    return table
