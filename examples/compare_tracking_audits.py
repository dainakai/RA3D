"""Compare two calibrated tracking audits on the same labeled particle motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_tracking import edges, summarize_deltas
from ra3d.io import read_table, require_columns, require_integer, require_unique, sha256, write_json
from ra3d.tracks import read_tracks


def counts(a, b):
    return {
        "eligible": len(a),
        "reference": int(a.sum()),
        "other": int(b.sum()),
        "both": int((a & b).sum()),
        "lost": int((a & ~b).sum()),
        "gained": int((~a & b).sum()),
    }


def load_audit(directory, tracks, digest):
    report = json.loads((directory / "tracking.json").read_text(encoding="utf-8"))
    if report["truth_xy"] != "micrometres":
        raise ValueError("Audit both runs using --truth-xy-um and the same --xy-gate-um")
    if report["particles_sha256"] != digest:
        raise ValueError("The two audits must use the supplied particle truth file")
    if sha256(tracks) != report["tracks_sha256"]:
        raise ValueError("The linked tracks differ from the audited table")
    if sha256(directory / "mapping.parquet") != report["mapping_sha256"]:
        raise ValueError("The particle mapping changed after the audit")
    return report


def observations(source, report, truth, truth_index, pair, lag):
    directory, tracks = source
    mapped = read_table(directory / "mapping.parquet")
    rows = read_tracks(tracks)
    require_integer(mapped, ["frame", "observed_track_id", "source_particle_id"])
    require_unique(mapped, ["frame", "observed_track_id"])
    require_unique(mapped, ["frame", "source_particle_id"])
    if len(mapped) != report["matched"] or len(rows) != report["detections"]:
        raise ValueError("Unexpected number of observations in the audit")
    # Index into the integer ID arrays directly. An outer join can cast IDs
    # above 2**53 to indistinguishable floats when some detections are missing.
    i = truth_index.get_indexer(pd.MultiIndex.from_arrays([mapped.frame, mapped.source_particle_id]))
    track_index = pd.MultiIndex.from_arrays([rows.frame, rows.track_id])
    j = track_index.get_indexer(pd.MultiIndex.from_arrays([mapped.frame, mapped.observed_track_id]))
    if (i < 0).any() or (j < 0).any():
        raise ValueError("Unrecognized particle or track in the mapping")
    hit = np.zeros(len(truth), dtype=bool)
    hit[i] = True
    ids = np.full(len(truth), -1, dtype=np.int64)
    ids[i] = mapped.observed_track_id.to_numpy(np.int64)
    start, end = pair
    seen = hit[start] & hit[end]
    correct = seen & (ids[start] == ids[end])
    expected = report["endpoint_pairs"][str(lag)]
    if (
        len(start) != expected["true_edges"]
        or seen.sum() != expected["true_edges_detected_endpoints"]
        or correct.sum() != expected["correct_edges"]
    ):
        raise ValueError("Particle identities disagree with the audit")
    pitch = report["pixel_pitch_um"]
    depth = report["measurement_first_plane_um"] - report["volume_front_um"]
    z = depth + (rows.z.to_numpy(float)[j] - 1) * report["slice_spacing_um"]
    deltas = {}
    for key, measured in (
        ("x_um", rows.x.to_numpy(float)[j] * pitch),
        ("y_um", rows.y.to_numpy(float)[j] * pitch),
        ("depth_um", z),
        ("diameter_um", rows.diameter_px.to_numpy(float)[j] * pitch),
    ):
        target = "z_um" if key == "depth_um" else key
        values = np.full(len(truth), np.nan)
        values[i] = measured - truth[target].to_numpy(float)[i]
        if not np.isfinite(values[i]).all():
            raise ValueError("Invalid physical coordinates")
        deltas[key] = values
    deltas["xy_um"] = np.hypot(deltas.pop("x_um"), deltas.pop("y_um"))
    if (deltas["xy_um"][hit] > report["xy_gate_um"] + 1e-8).any():
        raise ValueError("Mapped particles fall outside the recorded XY gate")
    return hit, correct, deltas


def compare(particles, reference, other, lag):
    digest = sha256(particles)
    a, b = (load_audit(*source, digest) for source in (reference, other))
    shared = ("scene_id", "first_frame", "frames", "truth_id", "truth_observations", "particles_sha256")
    if any(a[k] != b[k] for k in shared) or not np.isclose(
        a["xy_gate_um"], b["xy_gate_um"], atol=0, rtol=1e-12
    ):
        raise ValueError("Use the same recording, truth IDs, frame range and physical XY gate")
    truth = read_table(particles)
    if "center_in_volume" in truth:
        truth = truth.loc[truth.center_in_volume.eq(1)]
    key = a["truth_id"]
    require_integer(truth, ["frame", key])
    require_unique(truth, ["frame", key])
    require_columns(truth, ["x_um", "y_um", "z_um", "diameter_um"], finite=True)
    if truth.empty or len(truth) != a["truth_observations"]:
        raise ValueError("Unexpected number of particles in the truth table")
    index = pd.MultiIndex.from_arrays([truth.frame, truth[key]])
    pair = edges(truth, key, lag)
    left, retained_a, errors_a = observations(reference, a, truth, index, pair, lag)
    right, retained_b, errors_b = observations(other, b, truth, index, pair, lag)
    both = left & right
    common = both[pair[0]] & both[pair[1]]
    return {
        **{k: a[k] for k in (*shared, "xy_gate_um")},
        "lag_frames": lag,
        "reference_audit_sha256": sha256(reference[0] / "tracking.json"),
        "other_audit_sha256": sha256(other[0] / "tracking.json"),
        "coverage": counts(left, right),
        "all_pairs": counts(retained_a, retained_b),
        "common_pairs": counts(retained_a[common], retained_b[common]),
        "common_errors": {
            field: {
                "reference": summarize_deltas(errors_a[field][both]),
                "other": summarize_deltas(errors_b[field][both]),
            }
            for field in errors_a
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=Path, required=True, help="Shared particle truth in micrometres")
    for name in ("reference", "other"):
        parser.add_argument(f"--{name}", nargs=2, type=Path, metavar=("AUDIT_DIR", "TRACKS"), required=True)
    parser.add_argument("--lag", type=int, choices=(1, 10, 30, 100), default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a new comparison file")
    result = compare(args.particles, args.reference, args.other, args.lag)
    write_json(result, args.output)
    print("Matched in both runs", result["coverage"]["both"])
    print("Correct IDs among pairs seen in both runs", result["common_pairs"])


if __name__ == "__main__":
    main()
