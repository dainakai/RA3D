"""Compare two or three raw 3D track tables against released RA3D particle truth.

The published trajectories and the new HoloD3 measurements are independently
matched to the same particle centers in XY. Position and diameter errors share
an explicit denominator. Only development mappings may be used for training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ra3d.config import DEVELOPMENT_SEEDS, TERMINAL_SEED
from ra3d.io import require_integer, require_columns, require_unique, sha256, write_json, write_table
from ra3d.tracks import read_tracks


def ratio(count, base):
    return int(count) / int(base) if base else None


def edges(df, key, lag=1):
    """Each pair must have identical IDs and exactly `lag` frames between its endpoints."""
    frames = df.frame.to_numpy(np.int64)
    ids = df[key].to_numpy(np.int64)
    order = np.lexsort((frames, ids))
    f = frames[order]
    if lag == 1:
        keep = (np.diff(ids[order]) == 0) & (np.diff(f) == 1)
        return order[:-1][keep], order[1:][keep]
    # Dense group numbers avoid dependence on the magnitude of the input IDs.
    groups = np.r_[0, np.cumsum(np.diff(ids[order]) != 0)]
    address = groups * (int(np.ptp(f)) + lag + 1) + (f - f.min())
    next_row = np.searchsorted(address, address + lag)
    keep = next_row < len(df)
    keep[keep] = address[next_row[keep]] == (address[keep] + lag)
    return order[keep], order[next_row[keep]]


def assign(truth, rows, start, stop, gate):
    """Maximum-cardinality XY match, then minimize the sum of Euclidean distances."""
    match = np.full(len(truth), -1, dtype=np.int64)
    reverse = np.full(len(rows), -1, dtype=np.int64)
    tt = truth[["x_px", "y_px"]].to_numpy(float)
    yy = rows[["x", "y"]].to_numpy(float)
    bounds = np.arange(start, stop + 1)
    tb = np.searchsorted(truth.frame.to_numpy(), bounds)
    yb = np.searchsorted(rows.frame.to_numpy(), bounds)
    for i in range(len(tb) - 1):
        if yb[i + 1] == yb[i] or tb[i + 1] == tb[i]:
            continue
        dist = cdist(tt[tb[i] : tb[i + 1]], yy[yb[i] : yb[i + 1]])
        # Cost of a single forbidden match exceeds the sum of all legal costs.
        r, c = linear_sum_assignment(np.where(dist <= gate, dist, gate * (min(dist.shape) + 1)))
        ok = dist[r, c] <= gate
        r, c = r[ok] + tb[i], c[ok] + yb[i]
        match[r] = c
        reverse[c] = r
    return match, reverse


def summarize_deltas(values):
    if len(values) == 0:
        return {"n": 0}
    a = np.abs(values)
    return {
        "n": len(a),
        "mae": float(a.mean()),
        "median_absolute": float(np.median(a)),
        "p95_absolute": float(np.quantile(a, 0.95)),
        "median_signed": float(np.median(values)),
    }


def errors(truth, rows, match, keep, front):
    i = np.flatnonzero(keep)
    j = match[i]
    assert (j >= 0).all()
    depth_error = rows.depth_um.to_numpy()[j] - (front + truth.z_um.to_numpy()[i])
    diameter_error = rows.diam_um.to_numpy()[j] - truth.diameter_um.to_numpy()[i]
    xy = rows[["x", "y"]].to_numpy(float)[j] - truth[["x_px", "y_px"]].to_numpy(float)[i]
    return {
        "n": len(i),
        "xy_mean_distance_px": float(np.linalg.norm(xy, axis=1).mean()) if len(i) else None,
        "depth_um": summarize_deltas(depth_error),
        "diameter_um": summarize_deltas(diameter_error),
        "depth_abs_gt_5000um": int((np.abs(depth_error) > 5000).sum()),
        "diameter_abs_gt_10um": int((np.abs(diameter_error) > 10).sum()),
    }


def association(truth, rows, match, reverse, common, lag=1):
    """Exact endpoint comparisons. Intermediate observations are not required."""
    tp, tq = edges(truth, "particle_id", lag)
    yp, yq = edges(rows, "track_id", lag)
    expected = (match[tp] >= 0) & (match[tq] >= 0)
    shared = common[tp] & common[tq]
    ids = rows.track_id.to_numpy(np.int64)
    correct = np.zeros(len(tp), dtype=bool)
    correct[expected] = ids[match[tp[expected]]] == ids[match[tq[expected]]]
    observed = (reverse[yp] >= 0) & (reverse[yq] >= 0)
    true_ids = truth.particle_id.to_numpy(np.int64)
    same = true_ids[reverse[yp[observed]]] == true_ids[reverse[yq[observed]]]
    if same.sum() != correct.sum():
        raise RuntimeError("Inconsistent forward and reverse assignments")
    return {
        "true_edges": len(tp),
        "predicted_edges": len(yp),
        "correct_edges": int(correct.sum()),
        "precision": ratio(correct.sum(), len(yp)),
        "recall": ratio(correct.sum(), len(tp)),
        "predicted_edges_matched_endpoints": int(observed.sum()),
        "true_edges_detected_endpoints": int(expected.sum()),
        "association_precision": ratio(correct.sum(), observed.sum()),
        "association_recall": ratio(correct.sum(), expected.sum()),
        "common_true_edges": int(shared.sum()),
        "common_correct_edges": int((correct & shared).sum()),
        "common_association_recall": ratio((correct & shared).sum(), shared.sum()),
        "wrong_identity_edges_matched_endpoints": int(observed.sum() - correct.sum()),
        "predicted_edges_with_unmatched_endpoint": int(len(yp) - observed.sum()),
        "missed_true_edges_detected_endpoints": int(expected.sum() - correct.sum()),
    }


def compare(truth, tables, first, *, front, pitch, dz, slices, start, stop, gate):
    """Return paired metrics and a frame-specific track-to-particle mapping for the new run."""
    if set(tables) not in ({"frozen", "phase"}, {"frozen", "phase", "control"}) or set(first) != set(tables):
        raise ValueError(
            "Specify frozen and phase tables, an optional control and matching first-plane depths"
        )
    if not np.isfinite([front, pitch, dz, gate, *first.values()]).all() or min(pitch, dz, gate, slices) <= 0:
        raise ValueError("Invalid optical calibration or XY gate")
    if start < 0 or stop <= start or truth.empty:
        raise ValueError("Expected data in a nonempty frame interval")
    require_integer(truth, ["frame", "particle_id"], name="particles")
    require_unique(truth, ["frame", "particle_id"], name="particles")
    require_columns(truth, ["x_px", "y_px", "z_um", "diameter_um"], name="particles", finite=True)
    truth = truth.sort_values(["frame", "particle_id"]).reset_index(drop=True)
    if not truth.frame.between(start, stop - 1).all():
        raise ValueError("Out-of-range truth row")
    rows, assignments = {}, {}
    for method, table in tables.items():
        if table.empty or not table.frame.between(start, stop - 1).all():
            raise ValueError("Expected nonempty raw tracks within the measurement interval")
        require_integer(table, ["track_id", "frame"], name="tracks")
        require_unique(table, ["track_id", "frame"], name="tracks")
        require_columns(table, ["x", "y", "z", "diameter_px"], name="tracks", finite=True)
        x = table.sort_values(["frame", "x", "y", "z", "diameter_px"], kind="stable").reset_index(drop=True)
        x["depth_um"] = first[method] + (x.z - 1) * dz
        x["diam_um"] = x.diameter_px * pitch
        rows[method] = x
        assignments[method] = assign(truth, x, start, stop, gate)

    common = np.logical_and.reduce([a >= 0 for a, _ in assignments.values()])
    depth = front + truth.z_um.to_numpy()
    shared = (depth >= max(first.values())) & (depth <= min(first.values()) + (slices - 1) * dz)
    result = {
        "first_frame": start,
        "stop_frame_exclusive": stop,
        "xy_gate_px": gate,
        "generated_volume_front_um": front,
        "reconstruction_first_um": first,
        "pixel_pitch_um": pitch,
        "slice_spacing_um": dz,
        "slice_count": slices,
        "truth_observations": len(truth),
        "common_observations": int(common.sum()),
        "truth_in_shared_z_range": int(shared.sum()),
        "methods": {},
    }
    for method, x in rows.items():
        a, reverse = assignments[method]
        n = int((a >= 0).sum())
        result["methods"][method] = {
            "detections": len(x),
            "matched": n,
            "coverage": ratio(n, len(truth)),
            "in_volume_precision": ratio(n, len(x)),
            "track_ids_touched": int(x.track_id.nunique()),
            "all_matched": errors(truth, x, a, a >= 0, front),
            "common": errors(truth, x, a, common, front),
            "common_in_shared_z_range": errors(truth, x, a, common & shared, front),
            "common_outside_shared_z_range": errors(truth, x, a, common & ~shared, front),
            "adjacent_links": association(truth, x, a, reverse, common),
            "endpoint_pairs": {
                str(lag): association(truth, x, a, reverse, common, lag) for lag in (10, 30, 100)
            },
        }
    match, _ = assignments["phase"]
    hit = match >= 0
    mapping = pd.DataFrame(
        {
            "frame": truth.frame.to_numpy()[hit],
            "observed_track_id": rows["phase"].track_id.to_numpy()[match[hit]],
            "source_particle_id": truth.particle_id.to_numpy()[hit],
        }
    )
    return result, mapping


def audit(
    data,
    scene,
    run,
    link,
    output,
    gate=8.0,
    *,
    control_audit=None,
    control_tracks=None,
    published_validation=False,
):
    if published_validation:
        if scene != TERMINAL_SEED:
            raise ValueError(f"Published validation requires scene {TERMINAL_SEED}")
    elif scene not in DEVELOPMENT_SEEDS:
        raise ValueError("Use a development scene or explicitly select --published-validation")
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    summary_path = run / "pipeline_summary.json"
    summary = json.loads(summary_path.read_text())
    meta = json.loads((link / "ra3d_link.json").read_text())
    if sha256(summary_path) != meta.get("pipeline_summary_sha256"):
        raise ValueError("The linked measurements do not belong to this detector summary")
    pair = (meta["depth_source"], meta["diameter_source"])
    if pair not in {("rim_z_um", "rim_diameter_um"), ("slice_refined", "final_diameter_um")}:
        raise ValueError("Expected a phase run linked with --estimates rim or original")
    if not summary.get("performance_options", {}).get("rim_correction"):
        raise ValueError("The tracking comparison requires a phase-overlap HoloD3 run")
    if summary.get("acquisition", "").startswith("ra3d-") and str(scene) not in summary["acquisition"]:
        raise ValueError("HoloD3 acquisition and requested scene differ")
    optics = summary["optics"]
    if (optics["pixel_pitch_um"], optics["slice_spacing_um"], optics["slice_count"]) != (10, 100, 1024):
        raise ValueError(
            "This example requires the published 10 µm pixel pitch, 100 µm spacing and 1024 planes"
        )
    if (meta["pixel_pitch_um"], meta["slice_spacing_um"]) != (10, 100):
        raise ValueError("Linker calibration differs from the released scene")
    start = int(meta.get("frame_offset", 0))
    stop = start + int(summary["selected_frames"])
    if not 0 <= start < stop <= 6000:
        raise ValueError("Invalid frame range for this scene")
    stats = pd.read_csv(run / "frame_stats.csv").sort_values("frame")
    stats["frame"] += start
    if not (
        np.array_equal(stats.frame, np.arange(start, stop))
        and np.array_equal(stats.file.map(lambda f: int(Path(f).stem) - 1), stats.frame)
    ):
        raise ValueError("Frame ledger and one-based file numbers disagree")
    split = "validation" if published_validation else "train"
    suffix = f"{split}/seed{scene}"
    truth_path = data / "labels" / suffix / "particles.parquet"
    track_paths = {
        "frozen": data / "tracking" / suffix / "trajectory3d.parquet",
        "phase": link / "trajectory3d.parquet",
    }
    truth = pd.read_parquet(
        truth_path,
        filters=[("frame", ">=", start), ("frame", "<", stop), ("center_in_volume", "=", 1)],
        columns=["frame", "particle_id", "x_px", "y_px", "z_um", "diameter_um"],
    )
    if len(truth) != 200 * (stop - start) or not truth.groupby("frame").size().eq(200).all():
        raise ValueError("Expected 200 in-volume truth particles per frame")
    tables = {k: read_tracks(v) for k, v in track_paths.items()}
    tables["frozen"] = tables["frozen"].loc[tables["frozen"].frame.between(start, stop - 1)]
    counts = tables["phase"].groupby("frame").size().reindex(stats.frame, fill_value=0)
    if not np.array_equal(counts, stats.n_detections) or len(tables["phase"]) != meta["observations"]:
        raise ValueError("Linker row counts disagree with the HoloD3 frame ledger")
    digests = {name: sha256(path) for name, path in track_paths.items()}
    if meta.get("trajectory_sha256", digests["phase"]) != digests["phase"]:
        raise ValueError("Linked trajectory checksum mismatch")
    first = {"frozen": 64900.0, "phase": float(optics["reconstruction_start_um"])}
    provenance = dict(
        seed=scene,
        depth_repair=meta["depth_repair"],
        depth_source=meta["depth_source"],
        diameter_source=meta["diameter_source"],
        phase_detector=summary["detector"],
        phase_iterations=summary["phase_retrieval_iterations"],
        phase_fft_padding=summary["performance_options"]["fft_padding_side"],
        phase_processed_frames=summary["selected_frames"],
        phase_measurement_sha256=meta["sha256"],
        trajectory_sha256=digests,
        truth_sha256=sha256(truth_path),
        frozen_track_context="full-scene",
    )
    if published_validation:
        provenance.update(split="validation", use="evaluation only")
    if (control_audit is None) != (control_tracks is None):
        raise ValueError("Provide both --control-audit and --control-tracks")
    if control_audit is not None:
        control = json.loads(control_audit.read_text())
        expected = {
            key: value
            for key, value in provenance.items()
            if key not in {"trajectory_sha256", "phase_measurement_sha256"}
        }
        expected.update(
            first_frame=start,
            stop_frame_exclusive=stop,
            xy_gate_px=gate,
            pixel_pitch_um=10.0,
            slice_spacing_um=100.0,
            slice_count=1024,
            generated_volume_front_um=74900.0,
            reconstruction_first_um={"frozen": 64900.0, "phase": 64900.0},
        )
        for key, value in expected.items():
            if control.get(key) != value:
                raise ValueError(f"Control audit differs in {key}")
        if first["phase"] != 74900.0:
            raise ValueError("Use a first plane of 74900 µm for the aligned run with a control")
        digests["control"] = sha256(control_tracks)
        if control.get("trajectory_sha256") != {"frozen": digests["frozen"], "phase": digests["control"]}:
            raise ValueError("Control trajectory checksum mismatch")
        tables["control"] = read_tracks(control_tracks)
        first["control"] = 64900.0
        provenance["control_audit_sha256"] = sha256(control_audit)
        provenance["control_measurement_sha256"] = control["phase_measurement_sha256"]
    result, mapping = compare(
        truth,
        tables,
        first,
        front=74900.0,
        pitch=10.0,
        dz=100.0,
        slices=1024,
        start=start,
        stop=stop,
        gate=gate,
    )
    result.update(provenance)
    write_table(mapping, output / "mapping.parquet")
    write_json(result, output / "tracking.json")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scene", type=int, choices=DEVELOPMENT_SEEDS)
    selection.add_argument(
        "--published-validation",
        action="store_true",
        help=f"Evaluate released recording {TERMINAL_SEED} separately after freezing all model choices",
    )
    parser.add_argument("--run", type=Path, required=True, help="HoloD3 measurement directory")
    parser.add_argument("--link", type=Path, required=True, help="Raw ra3d link output directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xy-gate-px", type=float, default=8.0)
    parser.add_argument("--control-audit", type=Path, help="tracking.json from a 64900 µm phase run")
    parser.add_argument("--control-tracks", type=Path, help="Raw linked table used for that audit")
    args = parser.parse_args(argv)
    result = audit(
        args.data,
        TERMINAL_SEED if args.published_validation else args.scene,
        args.run,
        args.link,
        args.output,
        args.xy_gate_px,
        control_audit=args.control_audit,
        control_tracks=args.control_tracks,
        published_validation=args.published_validation,
    )
    print(f"{result['common_observations']:,} matched in all pipelines")
    for name, entry in result["methods"].items():
        print(
            name,
            "Mean absolute depth error (µm)",
            entry["common"]["depth_um"].get("mae"),
            "Adjacent-link recall",
            entry["adjacent_links"]["recall"],
        )


if __name__ == "__main__":
    main()
