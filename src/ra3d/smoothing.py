"""Python implementation of polynomial Z-GMM and reflected Savitzky–Golay smoothing.

The model and deterministic PRESS selection follow zsmooth_new.jl. Batched sufficient
statistics replace the per-trajectory Julia solves without changing the objective.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, asdict, replace
from functools import cached_property, lru_cache
import math
import time

import numpy as np
from scipy.signal import savgol_coeffs

from .io import require_columns, require_integer, require_unique

# Per-observation work can split anywhere. Keep each track intact for weighted sums
# and perform global reductions on the full arrays in the original order.
_OBSERVATION_BLOCK = 96 * 1024


def _fit_workers(rows, cpu_threads):
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, (int, np.integer)) or cpu_threads < 1:
        raise ValueError("CPU thread count must be a positive integer")
    return min(int(cpu_threads), max(1, rows // _OBSERVATION_BLOCK))


def _observations(rows, pool, calculate):
    if pool is None:
        return calculate(slice(None))
    result = np.empty(rows, dtype=np.float64)

    def fill(start):
        part = slice(start, start + _OBSERVATION_BLOCK)
        result[part] = calculate(part)

    # Each worker writes its own range. Iterating also propagates worker exceptions.
    for _ in pool.map(fill, range(0, rows, _OBSERVATION_BLOCK)):
        pass
    return result


@dataclass(frozen=True)
class SmoothingOptions:
    selection: str = "auto"
    degree: int = 2
    alpha: float = 0.0
    lambda0: float = 1e-6
    lambda_other: float = 1e-4
    em_max_iter: int = 100
    em_tol: float = 5e-5
    pi_init: float = 0.05
    outlier_variance_multiplier: float = 50.0
    tune_min_points: int = 8
    tune_max_trajectories: int = 512
    tune_relative_tolerance: float = 0.01
    sg_window: int = 7
    sg_order: int = 2

    def validate(self):
        if self.selection not in {"auto", "fixed"}:
            raise ValueError("Smoothing selection must be auto or fixed")
        if self.degree not in (1, 2) or min(self.lambda0, self.lambda_other) <= 0 or self.alpha < 0:
            raise ValueError("Use degree 1 or 2, positive ridge strengths, and nonnegative alpha")
        if not 0 < self.pi_init < 1 or self.outlier_variance_multiplier <= 1:
            raise ValueError("Invalid mixture initialization")
        if min(self.em_max_iter, self.tune_max_trajectories, self.tune_min_points) < 1 or self.em_tol <= 0:
            raise ValueError("Iteration, sample, and convergence settings must be positive")
        if self.sg_window < 3 or self.sg_window % 2 != 1 or self.sg_order < 1:
            raise ValueError("Savitzky–Golay requires an odd window >=3 and order >=1")


@lru_cache(maxsize=32)
def _filter(window, order, derivative):
    return savgol_coeffs(window, order, deriv=derivative, delta=1.0, use="conv")


def savgol_reflected(values, window=7, order=2, derivative=0):
    """Use odd reflection at both endpoints, including the derivative filter."""
    y = np.asarray(values, dtype=np.float64)
    w = min(window, len(y))
    w -= int(w % 2 == 0)
    p = min(order, w - 2)
    if w < 3 or p < derivative:
        return y.copy() if derivative == 0 else np.zeros(len(y))
    half = w // 2
    padded = np.concatenate((2 * y[0] - y[1 : half + 1][::-1], y, 2 * y[-1] - y[-half - 1 : -1][::-1]))
    return np.convolve(padded, _filter(w, p, derivative), mode="valid")


class PolynomialTracks:
    def __init__(self, tracks, options, *, backend="numpy"):
        self.accumulate = None
        if backend == "native":
            try:
                from ._native import polynomial_systems
            except ImportError as exc:
                raise RuntimeError(
                    "Native smoothing requires the optional extension. Rebuild with "
                    "RA3D_BUILD_NATIVE=1 python -m pip install -e . or use --backend numpy."
                ) from exc
            self.accumulate = polynomial_systems
        elif backend != "numpy":
            raise ValueError("Choose numpy or native for smoothing")
        self.table = tracks.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
        self.ids, self.group = np.unique(self.table.track_id.to_numpy(), return_inverse=True)
        self.n = len(self.ids)
        self.lengths = np.bincount(self.group, minlength=self.n)
        self.starts = np.r_[0, np.cumsum(self.lengths)[:-1]]
        frames = self.table.frame.to_numpy(float)
        spans = frames[self.starts + self.lengths - 1] - frames[self.starts]
        self.scale = float(max(1.0, np.max(spans)))
        self.tau = (frames - frames[self.starts][self.group]) / self.scale
        # Each power is traversed several times per iteration. Keep columns contiguous.
        self.phi = np.stack([self.tau**k for k in range(options.degree + 1)]).T
        self.z = self.table.z.to_numpy(float)
        if self.accumulate is not None:
            self.lengths = self.lengths.astype(np.longlong)
            self.z = np.require(self.z, requirements=["C", "A"])
        self.degree = options.degree
        self.precision = self._ridge(options)

    @staticmethod
    def _ridge(options):
        return np.diag(
            [options.lambda0]
            + [options.lambda_other + options.alpha * k * k for k in range(1, options.degree + 1)]
        )

    def with_regularization(self, options):
        """Share immutable observation arrays between trials of the same degree."""
        if self.degree != options.degree:
            raise ValueError("Changing degree requires a new design matrix")
        trial = copy(self)
        trial.precision = self._ridge(options)
        return trial

    @cached_property
    def _track_blocks(self):
        """Move each cut forward to the next track, coalescing cuts inside long tracks."""
        boundaries = np.r_[self.starts, len(self.z)]
        targets = np.arange(0, len(self.z), _OBSERVATION_BLOCK)
        cuts = np.unique(np.r_[np.searchsorted(self.starts, targets), self.n])
        blocks = []
        for first, stop in zip(cuts[:-1], cuts[1:], strict=True):
            rows = slice(boundaries[first], boundaries[stop])
            # Reuse local indices across EM iterations. Bincount sees the same
            # observations in the same order for every track as in a serial fit.
            blocks.append((rows, slice(first, stop), self.group[rows] - first))
        return blocks

    @staticmethod
    def _accumulate_numpy(phi, group, z, weight, matrices, rhs):
        n, p = rhs.shape
        for j in range(p):
            weighted = weight * phi[:, j] if j else weight
            rhs[:, j] = np.bincount(group, weights=weighted * z, minlength=n)
            for k in range(j, p):
                term = weighted * phi[:, k] if k else weighted
                value = np.bincount(group, weights=term, minlength=n)
                matrices[:, j, k] += value
                if k != j:
                    matrices[:, k, j] += value

    def systems(self, weight, *, pool=None):
        p = self.degree + 1
        if self.accumulate is not None:
            w = np.require(weight, dtype=np.float64, requirements=["C", "A"])
            raw = self.accumulate(self.lengths, self.phi.T, w, self.z)
            terms = np.frombuffer(raw, dtype=np.float64).reshape(self.n, p, p + 1)
            return self.precision + terms[:, :, :p], terms[:, :, p].copy()
        matrices = np.broadcast_to(self.precision, (self.n, p, p)).copy()
        rhs = np.empty((self.n, p), dtype=np.float64)
        if pool is None or len(self._track_blocks) == 1:
            self._accumulate_numpy(self.phi, self.group, self.z, weight, matrices, rhs)
        else:

            def fill(block):
                rows, tracks, groups = block
                self._accumulate_numpy(
                    self.phi[rows], groups, self.z[rows], weight[rows], matrices[tracks], rhs[tracks]
                )

            # The output slices are disjoint. Consume the iterator before solving.
            for _ in pool.map(fill, self._track_blocks):
                pass
        return matrices, rhs

    def solve(self, weight, prior, *, pool=None):
        matrices, rhs = self.systems(weight, pool=pool)
        rhs += self.precision @ prior
        factor = np.linalg.cholesky(matrices)
        intermediate = np.linalg.solve(factor, rhs[..., None])
        return np.linalg.solve(factor.transpose(0, 2, 1), intermediate)[..., 0]

    def prediction(self, beta, *, pool=None, squared_residual=False):
        # Sum in degree order without expanding beta into an observations × powers matrix.
        def calculate(part):
            groups = self.group[part]
            out = beta[groups, 0]
            for k in range(1, self.degree + 1):
                out += self.phi[part, k] * beta[groups, k]
            if squared_residual:
                # Advanced indexing above gives this block its own output buffer.
                np.subtract(self.z[part], out, out=out)
                np.square(out, out=out)
            return out

        return _observations(len(self.group), pool, calculate)


def _posterior(residual_sq, pi_out, var0, var1):
    lp0 = np.log(1 - pi_out + 1e-12) - 0.5 * np.log(2 * np.pi * var0) - 0.5 * residual_sq / var0
    lp1 = np.log(pi_out + 1e-12) - 0.5 * np.log(2 * np.pi * var1) - 0.5 * residual_sq / var1
    return np.clip(np.exp(lp1 - np.logaddexp(lp0, lp1)), 0.0, 1.0)


def fit_z_gmm(tracks, options=SmoothingOptions(), progress=None, *, backend="numpy", cpu_threads=1):
    options.validate()
    workers = _fit_workers(len(tracks), cpu_threads)
    p = PolynomialTracks(tracks, options, backend=backend)
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        return _fit(p, options, progress, pool=pool)


def _fit(p, options, progress=None, *, pool=None):
    def probabilities(residual_sq, pi_out, var0, var1, weight=None):
        def calculate(part):
            prob = _posterior(residual_sq[part], pi_out, var0, var1)
            # Consume the probabilities while the block is still in cache.
            # The last posterior update does not need a new polynomial fit.
            if weight is not None:
                weight[part] = (1 - prob) / var0 + prob / var1
            return prob

        return _observations(len(residual_sq), pool, calculate)

    weight = np.ones(len(p.z))
    beta = p.solve(weight, np.zeros(options.degree + 1), pool=pool)
    prior = beta.mean(axis=0)
    beta = p.solve(weight, prior, pool=pool)
    residual_sq = p.prediction(beta, pool=pool, squared_residual=True)
    var0 = max(1e-9, float(np.mean(residual_sq)))
    var1 = max(var0 * 1.000001, var0 * options.outlier_variance_multiplier)
    pi_out = options.pi_init
    converged = False
    new = np.array([pi_out, var0, var1, np.linalg.norm(beta, axis=1).mean()])
    for iteration in range(1, options.em_max_iter + 1):
        old = new
        posterior = probabilities(residual_sq, pi_out, var0, var1, weight)
        outlier_mass = np.sum(posterior)
        pi_out = float(np.clip(outlier_mass / len(posterior), 1e-9, 1 - 1e-9))
        beta = p.solve(weight, prior, pool=pool)
        residual_sq = p.prediction(beta, pool=pool, squared_residual=True)
        var0 = max(1e-9, float(np.sum((1 - posterior) * residual_sq) / max(np.sum(1 - posterior), 1e-9)))
        var1 = max(var0 * 1.000001, float(np.sum(posterior * residual_sq) / max(outlier_mass, 1e-9)))
        new = np.array([pi_out, var0, var1, np.linalg.norm(beta, axis=1).mean()])
        difference = float(np.max(np.abs(new - old) / (np.abs(old) + 1e-8)))
        if progress and (iteration == 1 or iteration % 10 == 0):
            progress({"stage": "z_gmm", "iteration": iteration, "relative_change": difference})
        if difference <= options.em_tol:
            converged = True
            break
    posterior = probabilities(residual_sq, pi_out, var0, var1)
    state = {
        "pi_out": pi_out,
        "sigma2_normal": var0,
        "sigma2_outlier": var1,
        "time_scale": p.scale,
        "prior_mean": prior.tolist(),
        "iterations": iteration,
        "final_diff": difference,
        "converged": converged,
    }
    return p, beta, posterior, state


def press_objective(p, beta, posterior, state):
    weight = (1 - posterior) / state["sigma2_normal"] + posterior / state["sigma2_outlier"]
    matrices, _ = p.systems(weight)
    inverse = np.linalg.inv(matrices)
    leverage = weight * np.einsum("ij,ijk,ik->i", p.phi, inverse[p.group], p.phi)
    errors = np.abs((p.z - p.prediction(beta)) / np.maximum(1 - leverage, 1e-6))
    score_weight = np.clip(1 - posterior, 1e-6, 1.0)
    order = np.argsort(errors, kind="stable")
    index = min(
        int(np.searchsorted(np.cumsum(score_weight[order]), 0.99 * score_weight.sum())), len(order) - 1
    )
    p99 = float(errors[order[index]])
    return float(np.sqrt(np.sum(np.minimum(errors, p99) ** 2 * score_weight) / score_weight.sum()))


def select_options(tracks, options=SmoothingOptions(), progress=None, *, backend="numpy", cpu_threads=1):
    options.validate()
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, (int, np.integer)) or cpu_threads < 1:
        raise ValueError("CPU thread count must be a positive integer")
    if options.selection == "fixed":
        return options, {"selection": "fixed", "selected": asdict(options), "candidates": []}
    lengths = tracks.groupby("track_id").size().rename("length").reset_index()
    eligible = lengths.loc[lengths.length >= options.tune_min_points].sort_values(["length", "track_id"])
    if eligible.empty:
        raise ValueError(
            f"Automatic smoothing needs trajectories with at least {options.tune_min_points} points; use fixed settings for shorter inputs"
        )
    if len(eligible) > options.tune_max_trajectories:
        idx = np.unique(np.rint(np.linspace(1, len(eligible), options.tune_max_trajectories)).astype(int) - 1)
        eligible = eligible.iloc[idx]
    sample = tracks.loc[tracks.track_id.isin(eligible.track_id)]
    designs = {
        degree: PolynomialTracks(sample, replace(options, degree=degree), backend=backend)
        for degree in (1, 2)
    }
    candidates = [
        replace(options, degree=degree, alpha=alpha, lambda_other=lam)
        for degree in (1, 2)
        for lam in (1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0)
        for alpha in ((0.0, 1e-4, 1e-2) if degree == 2 else (0.0,))
    ]

    def evaluate(candidate):
        start = time.monotonic()
        design = designs[candidate.degree].with_regularization(candidate)
        p, beta, posterior, state = _fit(design, candidate)
        return {
            "degree": candidate.degree,
            "alpha": candidate.alpha,
            "lambda_other": candidate.lambda_other,
            "objective": press_objective(p, beta, posterior, state),
            "em_converged": state["converged"],
            "iterations": state["iterations"],
            "seconds": time.monotonic() - start,
        }

    # map retains the grid order for progress and tie breaking, independent of completion order.
    workers = min(len(candidates), int(cpu_threads))
    results = []
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        ordered = pool.map(evaluate, candidates) if pool else map(evaluate, candidates)
        for entry in ordered:
            results.append(entry)
            if progress:
                progress(
                    {
                        "stage": "smoothing_selection",
                        "candidate": len(results),
                        "total": len(candidates),
                        **entry,
                    }
                )
    converged = [r for r in results if r["em_converged"] and math.isfinite(r["objective"])]
    if not converged:
        raise ValueError(
            "No smoothing selection candidate converged; increase em_max_iter or choose fixed settings"
        )
    best = min(r["objective"] for r in converged)
    near = [r for r in converged if r["objective"] <= best * (1 + options.tune_relative_tolerance)]
    selected = min(near, key=lambda r: (r["degree"], r["objective"], -r["lambda_other"], -r["alpha"]))
    chosen = replace(
        options, degree=selected["degree"], alpha=selected["alpha"], lambda_other=selected["lambda_other"]
    )
    return chosen, {
        "selection": "auto",
        "sampled_trajectories": len(eligible),
        "sampled_points": len(sample),
        "selected": selected,
        "candidates": results,
        "minimum_objective": best,
    }


def smooth_tracks(tracks, options=SmoothingOptions(), progress=None, *, backend="numpy", cpu_threads=1):
    table = tracks.rename(columns={"xc": "x", "yc": "y", "slice": "z"})
    require_columns(table, ["track_id", "frame", "x", "y", "z", "diameter_px"], finite=True)
    require_integer(table, ["track_id", "frame"])
    require_unique(table, ["track_id", "frame"])
    if table.empty:
        raise ValueError("No trajectories to smooth")
    selected, tuning = select_options(table, options, progress, backend=backend, cpu_threads=cpu_threads)
    p, beta, posterior, state = fit_z_gmm(table, selected, progress, backend=backend, cpu_threads=cpu_threads)
    result = p.table.copy()
    result["z"] = p.prediction(beta)
    result["vz"] = (
        np.sum(
            np.stack([k * p.tau ** (k - 1) * beta[p.group, k] for k in range(1, selected.degree + 1)]), axis=0
        )
        / p.scale
    )
    result["postOutProb"] = posterior
    for axis in "xy":
        smooth = []
        velocity = []
        values = p.table[axis].to_numpy(float)
        for start, length in zip(p.starts, p.lengths):
            original = values[start : start + length]
            smooth.append(savgol_reflected(original, selected.sg_window, selected.sg_order))
            velocity.append(savgol_reflected(original, selected.sg_window, selected.sg_order, 1))
        result[axis] = np.concatenate(smooth)
        result["v" + axis] = np.concatenate(velocity)
    audit = {"options": asdict(selected), "tuning": tuning, "fit": state}
    if backend != "numpy":
        audit["backend"] = backend
    if cpu_threads != 1:
        audit["selection_workers"] = min(int(cpu_threads), len(tuning["candidates"]))
        audit["fit_workers"] = _fit_workers(len(table), cpu_threads)
    return result, audit
