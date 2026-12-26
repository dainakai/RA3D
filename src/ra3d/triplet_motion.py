"""Recheck likely triplets using competing lags and robust incoming and outgoing trajectories."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .contact_timing import _observations, _split_cost
from .extended_motion import _line_fit
from .triplets import TRIPLET_IDS, LAGS

# Retain lower-ranked alternatives as context, even when they cannot trigger a fit.
EVIDENCE_FLOOR = 0.001
FIT_FLOOR = 0.003
SPANS = ((2, 12), (5, 26))
_FIT_BLOCK = 6000
MOTION_LABEL = dict(frame_tolerance=2, xy_tolerance_um=100.0, z_tolerance_um=500.0)
MOTION_PARAMS = dict(
    max_iter=150,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    learning_rate=0.07,
    l2_regularization=2.0,
    early_stopping=False,
    random_state=17,
)
MOTION_RECIPE = dict(
    evidence_floor=EVIDENCE_FLOOR,
    fit_floor=FIT_FLOOR,
    spans=[list(pair) for pair in SPANS],
    label=MOTION_LABEL,
    parameters=MOTION_PARAMS,
    selection="rescore_before_suppression",
)


def _competition(events, features, scores):
    """Group in descending score order, copying the full feature vector only for each winner."""
    evidence = np.flatnonzero(scores >= EVIDENCE_FLOOR)
    rows = evidence[np.argsort(-scores[evidence], kind="stable")]
    keys = ["candidate_frame", "child_track_id"]
    ordered = pd.DataFrame({k: events[k].to_numpy()[rows] for k in keys})
    group = ordered.groupby(keys, sort=False).ngroup().to_numpy(np.intp)

    # Group numbers follow first appearances. Once scores fall below the fit
    # threshold, new groups cannot win, but older groups can still gain evidence.
    n = int(group[scores[rows] >= FIT_FLOOR].max(initial=-1)) + 1
    eligible = group < n
    rows, group = rows[eligible], group[eligible]
    q = scores[rows]
    first = np.full(n, len(rows), dtype=np.intp)
    np.minimum.at(first, group, np.arange(len(rows)))
    winners = rows[first]
    best = events.iloc[winners].reset_index(drop=True)
    best["score"] = scores[winners]
    out = {
        "prior": q[first],
        "count": np.bincount(group, minlength=n),
        "sum": np.bincount(group, weights=q, minlength=n),
    }
    other = np.ones(len(rows), dtype=bool)
    other[first] = False
    runner = np.zeros(n)
    np.maximum.at(runner, group[other], q[other])
    out["runner"] = runner
    out["gap"] = out["prior"] - runner
    same_pair = np.ones(len(rows), bool)
    for key in TRIPLET_IDS[:2]:
        parents = events[key].to_numpy()[rows]
        same_pair &= parents == parents[first][group]
    for label, mask in [("same", same_pair), ("unrelated", ~same_pair)]:
        out[label + "_evidence"] = np.bincount(group[mask], weights=q[mask], minlength=n)
        out[label + "_number"] = np.bincount(group[mask], minlength=n)
    lags = features.lag.to_numpy()[rows]
    for lag in LAGS:
        k = lags == lag
        z = np.zeros(n)
        np.maximum.at(z, group[k], q[k])
        out[f"q{lag}"] = z
    _nearby(best, out)
    raw = features.iloc[winners].reset_index(drop=True).add_prefix("raw_")
    # Only these four measurements are read by the trajectory fits.
    for key in ("raw_small", "raw_large", "raw_child", "raw_same_small"):
        best[key] = raw[key]
    return best, raw, pd.DataFrame(out).add_prefix("q_")


def _nearby(best, out):
    """Summarize competing peaks, including a persistent object on either side of contact."""
    n = len(best)
    pos = best[["candidate_frame", "x_um", "y_um", "z_um"]].to_numpy(float)
    graph = cKDTree(pos / [12, 900, 900, 2000]).query_pairs(1.0 + 1e-10, p=np.inf, output_type="ndarray")
    i, j = graph.T
    i, j = np.r_[i, j], np.r_[j, i]
    diff = pos[j] - pos[i]
    d = np.linalg.norm(diff[:, 1:3], axis=1)
    dt = diff[:, 0]
    ids = best.child_track_id.to_numpy()
    for name, mask in [
        ("ahead", (dt > 0) & (d <= 350)),
        ("behind", (dt < 0) & (d <= 350)),
        ("follow", (dt > 0) & (ids[i] == ids[j])),
        ("precede", (dt < 0) & (ids[i] == ids[j])),
        ("other", (abs(dt) <= 2) & (d <= 150) & (ids[i] != ids[j])),
    ]:
        top = np.zeros(n)
        a, b = i[mask], j[mask]
        np.maximum.at(top, a, out["prior"][b])
        out[name + "_score"] = top
        out[name + "_count"] = np.bincount(a, minlength=n)
        out[name + "_mass"] = np.bincount(a, weights=out["prior"][b], minlength=n)


def _measure(index, events, lo, hi, units, calibration, position_fits):
    """Fit both incoming tracks before contact and the proposed child afterwards."""
    frame = events.candidate_frame.to_numpy()
    xy = units.pixel_pitch_um
    scale = np.array([xy, xy, units.slice_spacing_um])
    groups = [index.find(events[k].to_numpy()) for k in TRIPLET_IDS]
    out = {}
    a, va, da = _line_fit(index, groups[0], frame, -hi, -lo, scale, "small", out)
    b, vb, db = _line_fit(index, groups[1], frame, -hi, -lo, scale, "large", out)
    c, vc, dc = _line_fit(index, groups[2], frame, lo, hi, scale, "child", out)
    share = (da**3 / (da**3 + db**3))[:, None]
    cen = b + share * (a - b)
    if position_fits is not None:
        position_fits.append((cen, c))
    v = vb + share * (va - vb)
    pos = events[["x_um", "y_um", "z_um"]].to_numpy(float, copy=True)
    pos[:, 2] -= calibration.offset_um(units)

    def distance(k, value):
        out[k + "_xy"] = np.hypot(value[:, 0], value[:, 1])
        out[k + "_z"] = abs(value[:, 2])

    for k, vec in [
        ("parent_gap", a - b),
        ("small_child", a - c),
        ("large_child", b - c),
        ("center", cen - c),
        ("momentum", v - vc),
        ("center_observation", cen - pos),
        ("child_observation", c - pos),
        ("relative", va - vb),
        ("small_velocity", va - vc),
        ("large_velocity", vb - vc),
    ]:
        distance(k, vec)
    out["volume_abs"] = abs(dc - np.cbrt(da**3 + db**3))
    out["gain"] = dc - np.fmax(da, db)
    out["growth_vs_single"] = np.fmin(abs(dc - da), abs(dc - db)) - out["volume_abs"]
    out["large_change"] = abs(events.raw_large.to_numpy() - db)
    out["small_change"] = abs(events.raw_small.to_numpy() - da)
    out["child_change"] = abs(events.raw_child.to_numpy() - dc)
    out["child_against_parent"] = np.minimum(
        abs(events.raw_child.to_numpy() - da), abs(events.raw_child.to_numpy() - db)
    )
    out["relative_momentum"] = out["momentum_xy"] / (
        0.2 + np.fmin(out["small_velocity_xy"], out["large_velocity_xy"])
    )
    out["relative_center"] = out["center_xy"] / (1.0 + np.fmin(out["small_child_xy"], out["large_child_xy"]))
    rs = (da + db) * 0.5
    for k in [2, 3]:
        d = (a - b)[:, :k]
        dv = (va - vb)[:, :k]
        speed = np.linalg.norm(dv, axis=1)
        closest = -np.sum(d * dv, axis=1) / (speed**2 + 1e-2)
        sep = np.linalg.norm(d + dv * closest[:, None], axis=1)
        out[f"{k}_gap"] = np.linalg.norm(d, axis=1) - rs
        out[f"{k}_closest"] = closest
        out[f"{k}_min"] = sep - rs
        out[f"{k}_contact"] = closest - np.sqrt(np.maximum(rs**2 - sep**2, 0)) / (speed + 0.01)
    _transition(index, events, units, a, va, da, b, vb, db, c, vc, dc, out)
    return pd.DataFrame(out).add_prefix(f"fit{hi}_")


def _transition(index, events, units, a, va, da, b, vb, db, c, vc, dc, out):
    """Compare the continuing parent with the outgoing path. A new track uses the larger parent as a reference."""
    same_small = events.raw_same_small.to_numpy().astype(bool)[:, None]
    before = np.where(same_small, a, b)
    before_v = np.where(same_small, va, vb)
    before_d = np.where(same_small[:, 0], da, db)
    times = np.arange(-8, 9)
    valid, loc, d = _observations(index, events, units, track="child_track_id")

    def cost(point, vel, size):
        # Work one coordinate at a time to avoid temporary N × 17 × 3 blocks.
        def residual(k):
            return loc[:, :, k] - point[:, k, None] - times * vel[:, k, None]

        dx, dy = residual(0), residual(1)
        scale = 0.05 * size[:, None]
        xy = np.sqrt(dx * dx + dy * dy) / np.maximum(4.0, scale)
        z = abs(residual(2)) / np.maximum(50.0, 0.5 * size[:, None])
        dd = abs(d - size[:, None]) / np.maximum(2.0, scale)
        return np.log1p(xy**2) + 0.5 * np.log1p(z**2) + 0.5 * np.log1p(dd**2)

    pre, post = cost(before, before_v, before_d), cost(c, vc, dc)
    usable = valid & np.isfinite(pre) & np.isfinite(post)
    out.update({"split_" + name: v for name, v in _split_cost(pre, post, usable).items()})
    contrasts = [("diff", pre - post), ("best", np.minimum(pre, post))]
    for key, mask in [("left", times < 0), ("right", times >= 0)]:
        use = usable & mask
        count = use.sum(axis=1)
        out[key + "_n"] = count
        for what, z in contrasts:
            out[key + "_" + what] = np.where(use, z, 0.0).sum(axis=1) / np.maximum(count, 1)


def _fit_windows(index, best, units, calibration, position_fits, workers):
    if workers <= 1 or len(best) < 1024:
        return [_measure(index, best, lo, hi, units, calibration, position_fits) for lo, hi in SPANS]

    # Compute competition over the full recording before dividing the rows.
    # Each worker owns its position estimates. Join them in span and row order.
    def fit(part, lo, hi):
        paths = [] if position_fits is not None else None
        table = _measure(index, part, lo, hi, units, calibration, paths)
        return table, paths[0] if paths is not None else None

    fits = []
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        tasks = [
            [
                pool.submit(fit, best.iloc[start : start + _FIT_BLOCK], lo, hi)
                for start in range(0, len(best), _FIT_BLOCK)
            ]
            for lo, hi in SPANS
        ]
        for group in tasks:
            tables, points = zip(*(job.result() for job in group), strict=True)
            fits.append(pd.concat(tables, ignore_index=True))
            if position_fits is not None:
                position_fits.append(tuple(np.concatenate(items) for items in zip(*points, strict=True)))
    return fits


def verification_features(
    events, features, scores, index, calibration, units, *, position_fits=None, workers=1
):
    """Score alternatives before suppression, then fit trajectories once per eligible child observation."""
    best, raw, competitors = _competition(events, features, scores)
    fits = _fit_windows(index, best, units, calibration, position_fits, workers)
    x = pd.concat([raw, competitors, *fits], axis=1).astype("float32")
    children = best.loc[:, [*events.columns, "score"]].rename(columns={"score": "triplet_initial_score"})
    return children, x
