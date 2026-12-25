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
    return _perturb(tracks, scene_id, case, seed, None)


def perturb_with_mapping(tracks, mapping, scene_id, case, *, seed):
    """Carry training labels through row loss and ID splits, separately from the feature table."""
    return _perturb(tracks, scene_id, case, seed, mapping)


def _perturb(tracks, scene_id, case, seed, mapping):
    if case not in CASES:
        raise ValueError(f"Unknown measurement perturbation {case}")
    columns = ["track_id", "frame", "x", "y", "z", "diameter_px"]
    table = ordered_observations(tracks)[columns].reset_index(drop=True).copy()
    n = len(table)
    if case == "clean" or not n:
        return table if mapping is None else (table, mapping)
    if mapping is not None:
        origins = table[["frame", "track_id"]].rename(columns={"track_id": "observed_track_id"})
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
    if mapping is not None:
        # Join on the original observation before replacing its key with the new fragment ID.
        origins["fragment"] = table.track_id
        if case in ("missing", "all"):
            origins = origins.loc[keep]
        mapped = origins.merge(
            mapping[["frame", "observed_track_id", "source_particle_id"]],
            on=["frame", "observed_track_id"],
            how="inner",
            validate="one_to_one",
        )
        mapped["observed_track_id"] = mapped.pop("fragment")
    if case in ("missing", "all"):
        table = table.loc[keep].reset_index(drop=True)
    return table if mapping is None else (table, mapped)
