"""Command-line entry point for the RA3D research and review workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__


def emit(value):
    from .io import json_value

    print(json.dumps(json_value(value), allow_nan=False), flush=True)


def parser():
    root = argparse.ArgumentParser(
        prog="ra3d", description="Reproduce, train, infer, and review 3D particle collisions."
    )
    root.add_argument("--version", action="version", version=f"RA3D {__version__}")
    sub = root.add_subparsers(dest="command", required=True)

    def command(name, description):
        return sub.add_parser(name, help=description, description=description)

    def runtime(p):
        p.add_argument("--device", default="cpu", help="cpu or cuda:N; CPU is the portable default")
        p.add_argument("--cpu-threads", type=int, default=4)

    def image_runtime(p):
        runtime(p)
        p.add_argument(
            "--image-prefetch",
            action=argparse.BooleanOptionalAction,
            help="Overlap image decoding and segmentation with reconstruction. Defaults to on for CUDA.",
        )

    def tree_runtime(p):
        p.add_argument(
            "--tree-device",
            default="cpu",
            help=(
                "Use cpu (default), native (optional C++ CPU) or cuda:N (Triton) for eligible classifiers. "
                "Native also accelerates triplet search."
            ),
        )

    def depth_stability(p):
        p.add_argument(
            "--stable-depth-features",
            action="store_true",
            help="Treat v6 axial fit errors below 1e-8 µm or µm/frame as zero before refinement and ranking",
        )

    def depth_options(p, required, *, linked=False):
        p.add_argument(
            "--measurement-first-plane-um",
            type=float,
            required=required and not linked,
            help="Camera distance of slice 1 in the raw measured tracks"
            + (" (read from --link-run when recorded)" if linked else ""),
        )
        p.add_argument(
            "--event-origin-um",
            type=float,
            required=required,
            help="Depth to report as zero, in the same coordinates as the measured first plane or z_um",
        )

    def projection_options(p, required, *, linked=False):
        depth_options(p, required, linked=linked)
        p.add_argument(
            "--blend-xy", action="store_true", help="Average XY with agreeing parent and child projections"
        )

    def track_units(p):
        p.add_argument("--pixel-pitch-um", type=float, help="Use the link run's pitch or default to 10")
        p.add_argument("--slice-spacing-um", type=float, help="Use the link run's spacing or default to 100")
        p.add_argument(
            "--fps",
            type=float,
            help="Frames per second. Required for normalization, otherwise stored rate or 4000.",
        )
        p.add_argument("--image-size-px", type=int, help="Square side, default 1024 or the normalized field")

    def physical_field(p):
        p.add_argument(
            "--via-micrometres",
            action="store_true",
            help="When normalizing indices, match a float64 conversion to µm relative to the event origin.",
        )
        p.add_argument(
            "--field-width-um", type=float, help="Physical width for normalization unless the link records it"
        )
        p.add_argument("--field-height-um", type=float, help="Default to the field width")
        p.add_argument(
            "--depth-min-um", type=float, help="Near boundary relative to event zero, paired with max"
        )
        p.add_argument(
            "--depth-max-um", type=float, help="Far boundary relative to event zero, paired with min"
        )

    def raw_inputs(p):
        raw = p.add_mutually_exclusive_group(required=True)
        raw.add_argument("--tracks", help="Raw, unsmoothed trajectory table")
        raw.add_argument(
            "--physical-tracks",
            help="Normalize and score a CSV/Parquet table in µm. Set --fps and --field-width-um.",
        )
        raw.add_argument(
            "--link-run", help="RA3D link directory with a checked raw table and optical settings"
        )
        p.add_argument(
            "--normalize",
            action="store_true",
            help="Normalize indexed --tracks or a sensor --link-run before inference. Set --fps.",
        )
        physical_field(p)
        p.add_argument("--output", required=True)
        p.add_argument("--scene-id", type=int, default=0)
        p.add_argument("--cpu-threads", type=int, default=4)
        p.add_argument("--compact", action="store_true", help="Write predictions.parquet and run.json only")
        tree_runtime(p)
        track_units(p)
        depth_options(p, True, linked=True)

    def trajectory(p):
        p.add_argument(
            "--tracks", required=True, help="Trajectory CSV/Parquet or directory of path_*.csv files"
        )
        p.add_argument("--acquisition", help="RA3D acquisition.yaml")

    p = command("download", "Selectively download verified data and model artifacts")
    p.add_argument(
        "--tier",
        action="append",
        required=True,
        help="Repeat for additional tiers; no holograms are downloaded implicitly",
    )
    p.add_argument("--scene", action="append")
    p.add_argument("--split", choices=["train", "validation"])
    p.add_argument("--output", default="data")
    p.add_argument("--repo", default="dnakaikit/RA3D")
    p.add_argument("--revision")
    p.add_argument("--extract", action="store_true")
    p.add_argument("--plan", action="store_true")
    p = command("list-data", "List dataset tiers and their download sizes")
    p.add_argument("--repo", default="dnakaikit/RA3D")
    p.add_argument("--revision")
    p.add_argument("--manifest")
    p = command("validate-acquisition", "Validate image synchronization and optical geometry")
    p.add_argument("acquisition")
    p = command("inspect-optics", "Check the HoloD3 field and depth coverage without loading images")
    p.add_argument("--acquisition", required=True, help="HoloD3 acquisition YAML")
    p.add_argument("--event-origin-um", type=float, required=True, help="Depth datum from the primary camera")
    p.add_argument("--depth-min-um", type=float, help="Requested near limit relative to the event origin")
    p.add_argument("--depth-max-um", type=float, help="Requested far limit relative to the event origin")
    p.add_argument("--require-coverage", action="store_true", help="Fail if any requested depth is missing")
    p.add_argument("--particles", help="Compare this HoloD3 run's summary with the exact acquisition file")
    p.add_argument("--output", help="Optional new JSON report path")
    p = command("detect", "Run the public HoloD3 Python detector/depth/diameter pipeline")
    p.add_argument("--holod3-root", required=True)
    p.add_argument("--holod3-python", help="Python executable from a separate HoloD3 environment")
    p.add_argument("--detector", choices=["yolo", "center", "rfdetr"], default="yolo")
    p.add_argument("--detector-weights", help="Checkpoint for the selected detector")
    phase = p.add_mutually_exclusive_group()
    phase.add_argument(
        "--phase-overlap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require phase overlap (scaled off the reference grid), or use --no-phase-overlap for portable-torch.",
    )
    phase.add_argument(
        "--phase-overlap-scaled",
        action="store_true",
        help="Require HoloD3's scaled phase search and direct projection even on the reference grid.",
    )
    p.add_argument("--acquisition", required=True, help="HoloD3 acquisition YAML")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--plan", action="store_true")
    for role in ["yolo", "depth-primary", "depth-fallback", "diameter"]:
        p.add_argument("--" + role + "-weights")
    runtime(p)
    p = command("check-measurements", "Compare original and rim estimates on the same isolated XY paths")
    p.add_argument("--particles", required=True, help="One complete HoloD3 measurement directory")
    p.add_argument("--max-step-um", type=float, required=True, help="Maximum XY displacement per frame")
    p.add_argument("--min-second-um", type=float, required=True, help="Minimum distance to a second neighbor")
    p.add_argument("--output", required=True, help="New JSON report path")
    p = command("link", "Link detected particles into trajectories with HoloD3-Linker")
    p.add_argument("--particles", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pixel-pitch-um", type=float, help="Override the run metadata or Linker inference")
    p.add_argument("--slice-spacing-um", type=float, help="Override the run metadata (fallback 100)")
    p.add_argument("--frame-offset", type=int, default=0, help="Add to the recorded frame before linking")
    p.add_argument(
        "--estimates",
        choices=["auto", "rim", "original", "paper"],
        default="auto",
        help="Prefer rim-corrected measurements (auto), require them (rim), use uncorrected sub-slices "
        "(original), or retain the historical slice and disable depth repair (paper)",
    )
    p.add_argument("--depth-repair", choices=["off", "audit", "split"], help="Default: split, off for paper")
    p.add_argument(
        "--physical-gates",
        action="store_true",
        help="Use 10 µm units for motion and size during association. Requires --compact and calibrated input",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Write linked Parquet, row IDs and diagnostics without the large CSV and per-track exports",
    )
    p = command("smooth", "Apply Python Z-GMM and Savitzky–Golay trajectory smoothing")
    p.add_argument("--tracks", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--selection", choices=["auto", "fixed"], default="auto")
    p.add_argument(
        "--backend",
        choices=["numpy", "native"],
        default="numpy",
        help="Accumulate polynomial systems with NumPy or the optional C++ extension",
    )
    p.add_argument(
        "--cpu-threads", type=int, default=1, help="Workers for parameter trials and large depth fits"
    )
    p.add_argument("--degree", type=int, default=2)
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--lambda-other", type=float, default=1e-4)
    p.add_argument("--em-max-iter", type=int, default=100)
    p = command("candidates", "Generate the permissive collision candidate pool")
    trajectory(p)
    p.add_argument("--output", required=True)
    p = command("features", "Compute trajectory or reconstructed-image candidate features")
    trajectory(p)
    p.add_argument("--candidates", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--kind", choices=["static", "image"], required=True)
    image_runtime(p)
    p = command("infer", "Run the complete collision cascade on your trajectories")
    projection_options(p, False)
    tree_runtime(p)
    trajectory(p)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--image-bank")
    p.add_argument(
        "--candidate-tracks",
        help="Raw linked tracks for candidate geometry and optional context reranking. Match --tracks keys.",
    )
    p.add_argument("--reranker", help="Optional event model from train-reranker")
    p.add_argument("--scene-id", type=int, default=0)
    image_runtime(p)
    p = command("predict", "Score precomputed paper92 feature tables")
    tree_runtime(p)
    p.add_argument("--features", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--scene-id", type=int, default=0)
    runtime(p)
    p = command("train-triplets", "Fit a two-parent and child classifier on raw linked recordings")
    p.add_argument(
        "--verify-motion",
        action="store_true",
        help="Train a second classifier on out-of-fold trajectory fits and competing proposals",
    )
    p.add_argument(
        "--augment-measurements",
        action="store_true",
        help="Train the motion verifier with additional noisy measurements and broken links. Includes --verify-motion.",
    )
    p.add_argument(
        "--learn-offsets",
        action="store_true",
        help="Learn contact time and position relative to the child. Includes --augment-measurements.",
    )
    p.add_argument(
        "--score-identities",
        action="store_true",
        help="Score whether the observed parents and child match their source identities. Includes --learn-offsets.",
    )
    p.add_argument(
        "--verify-delays",
        action="store_true",
        help="Add a second motion verifier for children observed shortly after contact. Includes --score-identities.",
    )
    p.add_argument(
        "--save-fold-models",
        action="store_true",
        help="Also validate and keep a reusable model excluding each training recording",
    )
    p.add_argument("--project", required=True, help="Use candidate_tracks or, if omitted, raw tracks")
    p.add_argument("--output", required=True)
    p.add_argument("--validate", action="store_true", help="Refit on all other training scenes for each fold")
    p.add_argument("--cpu-threads", type=int, default=4)
    depth_options(p, True)
    p = command(
        "inspect-triplets", "Load a triplet model and report its training units and inference options"
    )
    p.add_argument("--model", required=True, help="Directory from train-triplets or export-triplets")
    p.add_argument("--rescorer", help="Also check that a proposal rescorer belongs to this v6 fit")
    p.add_argument("--onset-model", help="Also check that an onset classifier belongs to this v6 fit")
    p = command("export-triplets", "Save an inference-only numeric copy of a fitted triplet model")
    p.add_argument("--model", required=True, help="Directory from train-triplets")
    p.add_argument("--output", required=True, help="New or empty directory for the exported model")
    for name, description in (
        (
            "train-triplet-rescorer",
            "Recheck plausible triplets using a classifier trained with noisy measurements",
        ),
        ("train-triplet-onset", "Learn when a proposed child may still show an incoming particle"),
    ):
        p = command(name, description)
        p.add_argument("--model", required=True, help="A v6 triplet model or its numeric export")
        p.add_argument("--project", required=True, help="Project used to train this model")
        p.add_argument("--output", required=True, help="New or empty directory for the supplemental weights")
        p.add_argument("--cpu-threads", type=int, default=4)
        p.add_argument(
            "--save-fold-models",
            action="store_true",
            help="Also fit a matching classifier for each saved fold of the original v6 fit",
        )
    p = command("infer-triplets", "Detect coalescence from raw tracks, including broken parent links")
    raw_inputs(p)
    p.add_argument("--model", required=True, help="Directory from train-triplets or export-triplets")
    p.add_argument(
        "--rescorer", help="Optional classifier from train-triplet-rescorer for noisy measurements (v6)"
    )
    p.add_argument(
        "--onset-model",
        help="Optional classifier from train-triplet-onset for apparently early children (v6)",
    )
    p.add_argument("--base-run", help="Optional calibrated RA3D run from the same raw observations")
    p.add_argument(
        "--keep-alternatives",
        action="store_true",
        help="Keep both sets of contact locations and lower the priority of nearby duplicates. Requires --base-run.",
    )
    p.add_argument(
        "--base-weight",
        type=float,
        default=1.0,
        help="Positive exponent on the base model's contribution to ranking. With --base-run, use 0.5 to favor triplets (default 1).",
    )
    p.add_argument(
        "--refine-position",
        action="store_true",
        help="Refine the contact location after suppression using incoming and outgoing motion fits (v2 or v3)",
    )
    p.add_argument(
        "--blend-velocity",
        action="store_true",
        help="Blend the learned XY correction with estimated travel to the corrected frame (v4–v6)",
    )
    p.add_argument(
        "--downrank-duplicates",
        action="store_true",
        help="Lower the rank of nearby repeat contacts without deleting them (standalone v4–v6)",
    )
    p.add_argument(
        "--suggest-identities",
        action="store_true",
        help="Suggest later observations for identity review without changing collision estimates (v5 or v6)",
    )
    p = command("infer-combined", "Smooth raw tracks and combine the two v6 detectors in memory")
    raw_inputs(p)
    depth_stability(p)
    p.add_argument(
        "--models", required=True, help="Directory containing contact-delayed, onset, trajectory and ranks"
    )
    p.add_argument(
        "--selection",
        choices=["auto", "fixed"],
        default="auto",
        help="Select smoothing parameters automatically or use fixed defaults for short tracks",
    )
    p.add_argument(
        "--keep-alternatives",
        action="store_true",
        help="Retain both locations and penalize nearby duplicates instead of merging positions",
    )
    p = command("train-track-model", "Fit a self-contained CPU model using trajectory features only")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--paper-root")
    source.add_argument("--prepared")
    p.add_argument("--output", required=True)
    p.add_argument("--validate", action="store_true", help="Also report conditional development metrics")
    p.add_argument(
        "--contact-timing",
        action="store_true",
        help="Use the transition along the continuing track to refine event coordinates. Includes --event-context.",
    )
    p.add_argument(
        "--event-context",
        action="store_true",
        help="Rank corrected events by contact geometry and competing proposals. Includes --refine-events.",
    )
    p.add_argument(
        "--refine-events",
        action="store_true",
        help="Fit a second correction for time and XYZ using signed motion. Includes extended motion and requires raw linked tracks.",
    )
    p.add_argument(
        "--fast-screen",
        action="store_true",
        help="Train for faster inference by keeping high scores and the best candidate per track pair in each five-frame interval.",
    )
    p.add_argument(
        "--extended-motion",
        action="store_true",
        help="Fit additional raw trajectory and continuation features. Supply raw and smoothed tracks at inference.",
    )
    p.add_argument("--cpu-threads", type=int, default=4)
    p = command("export-track-model", "Save an inference-only numeric copy of a trajectory model")
    p.add_argument("--model", required=True, help="Directory from train-track-model")
    p.add_argument("--output", required=True, help="New or empty directory for the exported model")
    p = command("build-rank-reference", "Pool training-fold static scores for trajectory inference")
    p.add_argument("--model", required=True, help="Trajectory model fitted with --prepared or its export")
    p.add_argument("--prepared", required=True, help="Original prepare-training --trajectory-only project")
    p.add_argument("--output", required=True, help="New or empty rank reference directory")
    p = command(
        "normalize-tracks", "Convert one linked recording to the supplied v6 models' coordinate system"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--physical-tracks", help="CSV/Parquet with x_um, y_um, z_um and diameter_um")
    source.add_argument("--tracks", help="CSV/Parquet with x, y, z (one-based slices) and diameter_px")
    source.add_argument("--link-run", help="Verified RA3D link directory in the sensor coordinate system")
    p.add_argument("--pixel-pitch-um", type=float, help="Effective object-plane pitch for indexed input")
    p.add_argument("--slice-spacing-um", type=float, help="Reconstruction spacing for indexed input")
    p.add_argument("--measurement-first-plane-um", type=float, help="Position of slice one for indexed input")
    p.add_argument("--event-origin-um", type=float, required=True, help="Z coordinate to report as zero")
    p.add_argument("--fps", type=float, required=True)
    physical_field(p)
    p.add_argument("--output", required=True)
    p = command("infer-tracks", "Detect collisions from trajectories alone without images")
    depth_stability(p)
    p.add_argument("--tracks", required=True)
    raw = p.add_mutually_exclusive_group()
    raw.add_argument(
        "--candidate-tracks",
        help="Raw trajectories with matching frame/track keys. Extended motion needs this or --link-run.",
    )
    raw.add_argument("--link-run", help="RA3D link directory for the raw observations and optical settings")
    p.add_argument("--compact", action="store_true", help="Write predictions.parquet and run.json only")
    tree_runtime(p)
    p.add_argument("--model", required=True, help="Directory from train-track-model or export-track-model")
    p.add_argument("--rank-reference", help="Compare proposals to training scores from build-rank-reference")
    p.add_argument("--output", required=True)
    p.add_argument("--scene-id", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=4)
    track_units(p)
    projection_options(p, False, linked=True)
    p = command("project-events", "Use raw parent and child motion to refine saved event positions")
    p.add_argument("--predictions", required=True, help="A refined event table for one recording")
    p.add_argument("--candidate-tracks", required=True, help="Original raw linked tracks for these events")
    p.add_argument("--pixel-pitch-um", type=float, required=True)
    p.add_argument("--slice-spacing-um", type=float, required=True)
    projection_options(p, True)
    p.add_argument("--output", required=True, help="New Parquet or CSV file for the projected events")
    p = command("cross-fit-images", "Make scene-excluded image proposals for custom reranker training")
    p.add_argument("--prepared", required=True, help="Full project from prepare-training")
    p.add_argument("--model", required=True, help="Local train output with its original OOF checkpoints")
    p.add_argument("--output", required=True, help="New image-fold directory or a matching partial run")
    runtime(p)
    p = command("train-reranker", "Fit a separate motion model from out-of-fold image proposals")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--paper-root", help="Released development data")
    source.add_argument("--prepared", help="Full training project used by cross-fit-images")
    p.add_argument("--image-folds", help="Completed cross-fit-images directory, required with --prepared")
    p.add_argument("--output", required=True)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument(
        "--contact-timing",
        action="store_true",
        help="Use the transition along the continuing track to refine event coordinates. Includes --event-context.",
    )
    p.add_argument(
        "--event-context",
        action="store_true",
        help="Refine coordinates and compare neighboring collisions using raw and smoothed tracks",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        help="Report conditional development results on out-of-fold proposals",
    )
    p = command("rerank", "Rerank one scene of corrected 3D events using smoothed trajectories")
    projection_options(p, False)
    p.add_argument("--candidate-tracks", help="Raw linked tracks, required for the context reranker")
    trajectory(p)
    p.add_argument("--predictions", required=True)
    p.add_argument("--model", required=True, help="Directory from train-reranker")
    p.add_argument("--output", required=True)
    p.add_argument("--score-column", default="score")
    p.add_argument("--cpu-threads", type=int, default=4)
    p = command("prepare-training", "Prepare scene-separated custom training and validation tables")
    p.add_argument("--project", required=True)
    p.add_argument(
        "--trajectory-only",
        action="store_true",
        help="Prepare just the training tracks and static scores for train-track-model",
    )
    p.add_argument(
        "--fewer-trees",
        action="store_true",
        help="Limit both trajectory screening classifiers to 128 boosting iterations. Use with --trajectory-only.",
    )
    p.add_argument("--output", required=True)
    image_runtime(p)
    p = command("train", "Fit a complete collision model, resuming completed stages")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--paper-root")
    source.add_argument("--prepared")
    p.add_argument("--output", required=True)
    p.add_argument("--reuse-oof", help="Explicit directory of audited OOF scores; default recomputes")
    runtime(p)
    p = command(
        "align-depth",
        "Translate final event depths for a different first plane at unchanged slice spacing and truth origin",
    )
    p.add_argument("--predictions", required=True, help="One complete scene after any optional reranking")
    p.add_argument(
        "--model-first-plane-um", type=float, required=True, help="First plane used during fitting"
    )
    p.add_argument(
        "--measurement-first-plane-um",
        type=float,
        required=True,
        help="First plane used for this acquisition",
    )
    p.add_argument("--output", required=True, help="New output table preserving the original model estimates")
    p = command("inspect-contacts", "Inspect parent visibility, diameter change and possible track splits")
    p.add_argument("--run", required=True, help="One triplets, trajectory or combined inference directory")
    p.add_argument("--tracks", required=True, help="Original raw linked track file used for candidates")
    p.add_argument("--min-score", type=float, default=0.0, help="Include scores at or above this value")
    p.add_argument("--output", required=True, help="New directory for contacts and inspection metadata")
    p = command("negative-control", "Count proposals on one recording known to contain no mergers")
    p.add_argument("--predictions", required=True)
    p.add_argument("--truth", required=True, help="Verified empty event table with a frame column")
    p.add_argument("--frames", type=int, required=True, help="All recorded frames, including empty ones")
    p.add_argument("--first-frame", type=int, default=0)
    p.add_argument("--score-column", default="score")
    p.add_argument("--threshold", type=float, required=True, nargs="+", help="Inclusive score limits")
    p.add_argument("--output", required=True, help="New JSON report path")
    p = command("export-events", "Report final event depths from a different origin without rescoring")
    p.add_argument("--run", required=True, help="Calibrated triplets, combined or projected trajectory run")
    p.add_argument(
        "--event-origin-um", type=float, required=True, help="New zero in the source coordinate system"
    )
    p.add_argument(
        "--output", required=True, help="New directory for events.csv, events.parquet and export.json"
    )
    p = command("compare-events", "Check agreement of two synchronized event lists without reference labels")
    for side in ("reference", "other"):
        p.add_argument(f"--{side}", required=True, help=f"Calibrated {side} run directory")
        p.add_argument(
            f"--{side}-origin-um",
            type=float,
            required=True,
            help=f"Distance to the common zero plane in the {side} run's coordinate system",
        )
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--review-budget", type=int, help="Per-run maximum, keeping ties together")
    selection.add_argument("--threshold", type=float, help="Inclusive minimum score in each run")
    p.add_argument("--frame-tolerance", type=int, default=2, help="Maximum frame difference (default 2)")
    p.add_argument("--xy-tolerance-um", type=float, default=100, help="Maximum XY distance (default 100 µm)")
    p.add_argument(
        "--z-tolerance-um", type=float, default=500, help="Maximum depth difference (default 500 µm)"
    )
    p.add_argument("--output", required=True, help="New directory for paired and unpaired proposals")
    p = command("evaluate", "Evaluate corrected events against exhaustive event truth")
    p.add_argument("--predictions", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--score-column", default="score")
    p.add_argument("--protocol", choices=["projected-xy", "3d"], default="projected-xy")
    p.add_argument("--frame-tolerance", type=int, default=5, help="Maximum frame error (default 5)")
    p.add_argument("--xy-tolerance-um", type=float, default=350, help="Maximum XY distance (default 350 µm)")
    p.add_argument("--z-tolerance-um", type=float, help="Maximum depth error in 3D (default 15000 µm)")
    p.add_argument("--threshold", type=float, help="Report counts and precision at a fixed score cutoff")
    p.add_argument(
        "--review-budget",
        type=int,
        nargs="+",
        metavar="N",
        help="Report matches within one or more pooled review limits, keeping equal scores together",
    )
    p.add_argument("--scene-column", help="Integer scene ID column in both files for pooled evaluation")
    p = command("reproduce", "Evaluate released results or refit the paper models")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--refit", action="store_true")
    p.add_argument(
        "--reuse-scores", action="store_true", help="Explicitly reuse released OOF scores in refitting"
    )
    runtime(p)
    p = command("review", "Start the offline visual review application at 127.0.0.1")
    p.add_argument("--run", help="Inference output directory; supplies predictions, tracks, and acquisition")
    p.add_argument("--predictions")
    p.add_argument("--tracks")
    p.add_argument("--workspace")
    p.add_argument("--acquisition")
    p.add_argument("--score-column", default="score")
    p.add_argument("--port", type=int, default=8765)
    runtime(p)
    return root


def _track_options(args):
    """Keep manual inputs explicit and never infer the event origin from the measurement plane."""
    from .config import Units
    from .tracks import checked_link

    args = argparse.Namespace(**vars(args))
    args.normalization = None
    if args.command in ("infer-triplets", "infer-combined"):
        fields = ("field_width_um", "field_height_um", "depth_min_um", "depth_max_um")
        if args.via_micrometres and (not args.normalize or args.physical_tracks is not None):
            raise ValueError("Use --via-micrometres with --normalize and indexed --tracks or --link-run")
        if args.physical_tracks is not None or args.normalize:
            from .physical_tracks import detector_units, read_normalized_recording

            if args.fps is None:
                raise ValueError("Supply --fps when normalizing tracks")
            if args.image_size_px is not None:
                raise ValueError("Use --field-width-um instead of --image-size-px when normalizing tracks")
            source = ("physical_tracks", "tracks", "link_run")
            scales = ("pixel_pitch_um", "slice_spacing_um", "measurement_first_plane_um")
            keys = (*source, *scales, *fields, "fps", "event_origin_um", "via_micrometres")
            args.tracks = read_normalized_recording(**{key: getattr(args, key) for key in keys})
            args.normalization = args.tracks.normalization
            args.units = detector_units(args.normalization)
            args.measurement_first_plane_um = args.event_origin_um
            return args
        if any(getattr(args, key) is not None for key in fields):
            raise ValueError("Use --normalize or --physical-tracks to specify a physical field")
    if args.link_run is not None:
        path, geometry, receipt = checked_link(args.link_run)
        args.normalization = receipt.get("normalization")
        size = receipt.get("measurement_grid", {}).get("image_size_px")
        if size is not None:
            width, height = size if isinstance(size, list) else (size, size)
            if width != height:
                raise ValueError("Use normalize-tracks before inference on a rectangular link run")
            geometry["image_size_px"] = width
        if args.normalization is not None:
            from .physical_tracks import detector_units

            args.units = detector_units(args.normalization)
            geometry.update(
                fps=args.units.fps,
                image_size_px=args.units.image_size_px,
                event_origin_um=args.normalization["event_origin_um"],
            )
            if args.event_origin_um is None:
                raise ValueError("Use --event-origin-um from the normalized run for calibrated projection")
        if args.command in ("infer-triplets", "infer-combined"):
            args.tracks = path
        else:
            args.candidate_tracks = path
        for key, value in geometry.items():
            explicit = getattr(args, key)
            if explicit is not None and explicit != value:
                raise ValueError(f"--{key.replace('_', '-')} conflicts with ra3d_link.json ({value})")
            # Trajectory inference only projects when the user requests it.
            if key == "measurement_first_plane_um" and args.event_origin_um is None:
                continue
            setattr(args, key, value)
    else:
        from .physical_tracks import check_manual_input

        check_manual_input(args.candidate_tracks if args.command == "infer-tracks" else args.tracks)
    if args.measurement_first_plane_um is None and args.event_origin_um is not None:
        raise ValueError("Supply --measurement-first-plane-um unless it is recorded in --link-run")
    if args.normalization is None:
        for key in ("pixel_pitch_um", "slice_spacing_um", "fps", "image_size_px"):
            if getattr(args, key) is None:
                setattr(args, key, getattr(Units, key))
        args.units = Units(args.pixel_pitch_um, args.slice_spacing_um, args.fps, args.image_size_px)
    return args


def run(args):
    from .io import read_table, write_table, write_json

    if hasattr(args, "cpu_threads") and args.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    name = args.command
    if name == "export-events":
        from .event_export import export_events

        return export_events(args.run, args.output, event_origin_um=args.event_origin_um)
    if name == "compare-events":
        from .event_agreement import compare_events

        return compare_events(**{k: v for k, v in vars(args).items() if k != "command"})
    if name == "normalize-tracks":
        from .physical_tracks import normalize_file

        return normalize_file(**{k: v for k, v in vars(args).items() if k != "command"})
    if name in ("infer-triplets", "infer-tracks", "infer-combined"):
        args = _track_options(args)
    if name in ("infer", "rerank", "infer-tracks", "project-events"):
        from .event_projection import EventProjection

        projection = None
        if args.measurement_first_plane_um is not None or args.event_origin_um is not None or args.blend_xy:
            if args.measurement_first_plane_um is None or args.event_origin_um is None:
                raise ValueError(
                    "Use --measurement-first-plane-um and --event-origin-um together for projection"
                )
            projection = EventProjection(args.measurement_first_plane_um, args.event_origin_um, args.blend_xy)
    if name == "download":
        from .datasets import download

        return download(
            args.output,
            tiers=args.tier,
            scenes=args.scene,
            split=args.split,
            repo_id=args.repo,
            revision=args.revision,
            extract=args.extract,
            dry_run=args.plan,
            progress=emit,
        )
    if name == "list-data":
        from .datasets import load_manifest

        manifest = load_manifest(repo_id=args.repo, revision=args.revision, local=args.manifest)
        tiers = {}
        for item in manifest["files"]:
            group = tiers.setdefault(item["tier"], {"files": 0, "bytes": 0})
            group["files"] += 1
            group["bytes"] += item["bytes"]
        return tiers
    if name == "validate-acquisition":
        from .acquisition import Acquisition

        return Acquisition.load(args.acquisition).validate()
    if name == "inspect-optics":
        from .optics import inspect_optics

        return inspect_optics(
            args.acquisition,
            event_origin_um=args.event_origin_um,
            depth_min_um=args.depth_min_um,
            depth_max_um=args.depth_max_um,
            require_coverage=args.require_coverage,
            particles=args.particles,
            output=args.output,
        )
    if name == "detect":
        from .upstream import detect

        weights = {
            role: getattr(args, role.replace("-", "_") + "_weights")
            for role in ["yolo", "detector", "depth-primary", "depth-fallback", "diameter"]
        }
        detect(
            args.acquisition,
            args.output,
            holod3_root=args.holod3_root,
            holod3_python=args.holod3_python,
            detector=args.detector,
            phase_overlap=args.phase_overlap,
            phase_overlap_scaled=args.phase_overlap_scaled,
            cpu_threads=args.cpu_threads,
            device=args.device,
            weights={k: v for k, v in weights.items() if v},
            limit=args.limit,
            dry_run=args.plan,
        )
        return {"output": args.output}
    if name == "check-measurements":
        from .measurement_consistency import check_measurements

        return check_measurements(
            args.particles, args.output, max_step_um=args.max_step_um, min_second_um=args.min_second_um
        )
    if name == "link":
        from .upstream import link

        result = link(
            args.particles,
            args.output,
            pixel_pitch_um=args.pixel_pitch_um,
            slice_spacing_um=args.slice_spacing_um,
            estimates=args.estimates,
            depth_repair=args.depth_repair,
            frame_offset=args.frame_offset,
            compact=args.compact,
            physical_gates=args.physical_gates,
        )
        if args.compact:
            return {"parquet": str(result.trajectory_parquet), "row_map": str(result.row_map)}
        return {
            "tracks": str(result.trajectory_dir),
            "parquet": str(Path(args.output) / "trajectory3d.parquet"),
        }
    if name == "smooth":
        from .smoothing import smooth_tracks, SmoothingOptions
        from .tracks import read_tracks

        result, audit = smooth_tracks(
            read_tracks(args.tracks),
            SmoothingOptions(
                selection=args.selection,
                degree=args.degree,
                alpha=args.alpha,
                lambda_other=args.lambda_other,
                em_max_iter=args.em_max_iter,
            ),
            emit,
            backend=args.backend,
            cpu_threads=args.cpu_threads,
        )
        write_table(result, args.output)
        write_json(audit, Path(args.output).with_suffix(".smoothing.json"))
        return audit["fit"]
    if name in {"candidates", "features"}:
        from .tracks import read_tracks
        from .features import generate_candidates, static_features, image_features
        from .acquisition import Acquisition, Reconstructor
        from .config import Units

        tracks = read_tracks(args.tracks)
        acq = Acquisition.load(args.acquisition) if args.acquisition else None
        if name == "candidates":
            result = generate_candidates(tracks, acq.units if acq else Units())
        else:
            candidates = read_table(args.candidates)
            if args.kind == "static":
                result = static_features(
                    candidates, tracks, units=acq.units if acq else Units(), progress=emit
                )
            else:
                if acq is None:
                    raise ValueError("Image features require --acquisition")
                result = image_features(
                    candidates,
                    tracks,
                    Reconstructor(acq, args.device, prefetch=args.image_prefetch),
                    progress=emit,
                    checkpoint_path=Path(args.output).with_suffix(".checkpoint.npz"),
                )
        write_table(result, args.output)
        return {"rows": len(result), "output": args.output}
    if name == "infer":
        from .workflow import infer

        result = infer(
            args.tracks,
            args.model,
            args.output,
            acquisition=args.acquisition,
            image_bank=args.image_bank,
            image_prefetch=args.image_prefetch,
            reranker=args.reranker,
            projection=projection,
            tree_device=args.tree_device,
            candidate_tracks=args.candidate_tracks,
            scene_id=args.scene_id,
            device=args.device,
            cpu_threads=args.cpu_threads,
            progress=emit,
        )
        return {"events": len(result), "output": args.output}
    if name == "predict":
        from .models import load_model
        from .cascade import predict_full
        from .tree_acceleration import tree_accelerator
        from threadpoolctl import threadpool_limits

        accelerator = tree_accelerator(args.tree_device)

        with threadpool_limits(limits=args.cpu_threads):
            predictions, audit = predict_full(
                read_table(args.features),
                load_model(args.model, device=args.device),
                scene_id=args.scene_id,
                accelerator=accelerator,
            )
        if accelerator is not None:
            audit["tree_acceleration"] = accelerator.audit()
        write_table(predictions, args.output)
        write_json(audit, Path(args.output).with_suffix(".audit.json"))
        return {"events": len(predictions), "output": args.output}
    if name == "inspect-triplets":
        from .triplet_model import TripletDetector

        return TripletDetector(args.model, rescorer=args.rescorer, onset_model=args.onset_model).summary()
    if name == "export-triplets":
        from .triplet_export import export_triplets

        return export_triplets(args.model, args.output)
    if name in ("train-triplet-rescorer", "train-triplet-onset"):
        if name == "train-triplet-onset":
            from .onset_training import train_triplet_onset as train_supplement
        else:
            from .triplet_rescorer import train_triplet_rescorer as train_supplement

        return train_supplement(
            args.model,
            args.project,
            args.output,
            cpu_threads=args.cpu_threads,
            save_fold_models=args.save_fold_models,
            progress=emit,
        )
    if name in ("train-triplets", "infer-triplets", "infer-combined"):
        from .event_projection import DepthCalibration

        calibration = DepthCalibration(args.measurement_first_plane_um, args.event_origin_um)
        if name == "infer-combined":
            from .combined import infer_combined

            return infer_combined(
                args.tracks,
                args.models,
                args.output,
                scene_id=args.scene_id,
                units=args.units,
                normalization=args.normalization,
                calibration=calibration,
                cpu_threads=args.cpu_threads,
                tree_device=args.tree_device,
                selection=args.selection,
                keep_alternatives=args.keep_alternatives,
                stable_depth_features=args.stable_depth_features,
                compact=args.compact,
                progress=emit,
            )

        if name == "train-triplets":
            from .triplet_model import train_triplets

            result = train_triplets(
                args.project,
                args.output,
                calibration=calibration,
                cpu_threads=args.cpu_threads,
                verify_motion=args.verify_motion,
                augment_measurements=args.augment_measurements,
                learn_offsets=args.learn_offsets,
                score_identities=args.score_identities,
                verify_delays=args.verify_delays,
                save_fold_models=args.save_fold_models,
                validate=args.validate,
                progress=emit,
            )
            return {
                "training_scenes": result["training_scenes"],
                "development": result["development"],
                "output": args.output,
            }
        from .triplet_model import infer_triplets

        return infer_triplets(
            args.tracks,
            args.model,
            args.output,
            scene_id=args.scene_id,
            units=args.units,
            normalization=args.normalization,
            calibration=calibration,
            cpu_threads=args.cpu_threads,
            tree_device=args.tree_device,
            compact=args.compact,
            base_run=args.base_run,
            base_weight=args.base_weight,
            keep_alternatives=args.keep_alternatives,
            refine_position=args.refine_position,
            blend_velocity=args.blend_velocity,
            suggest_identities=args.suggest_identities,
            downrank_duplicates=args.downrank_duplicates,
            rescorer=args.rescorer,
            onset_model=args.onset_model,
        )
    if name == "export-track-model":
        from .trajectory_export import export_track_model

        return export_track_model(args.model, args.output)
    if name == "build-rank-reference":
        from .rank_reference import build_rank_reference

        return build_rank_reference(args.model, args.prepared, args.output)
    if name == "train-track-model":
        from .track_model import train_track_model

        return train_track_model(
            args.paper_root or args.prepared,
            args.output,
            prepared=bool(args.prepared),
            cpu_threads=args.cpu_threads,
            validate=args.validate,
            extended_motion=args.extended_motion,
            fast_screen=args.fast_screen,
            refine_coordinates=args.refine_events,
            event_context=args.event_context,
            contact_timing=args.contact_timing,
            progress=emit,
        )
    if name in ("infer-tracks", "project-events"):
        from .config import Units

        if name == "project-events":
            from .tracks import read_tracks

            if Path(args.output).exists():
                raise FileExistsError("Choose a new path for projected events")
            units = Units(pixel_pitch_um=args.pixel_pitch_um, slice_spacing_um=args.slice_spacing_um)
            result = projection.from_tracks(
                read_table(args.predictions), read_tracks(args.candidate_tracks), units
            )
            write_table(result, args.output)
            return {"events": len(result), "projection": projection.audit(result), "output": args.output}

        from .track_model import infer_tracks

        return infer_tracks(
            args.tracks,
            args.model,
            args.output,
            rank_reference=args.rank_reference,
            stable_depth_features=args.stable_depth_features,
            scene_id=args.scene_id,
            units=args.units,
            normalization=args.normalization,
            cpu_threads=args.cpu_threads,
            tree_device=args.tree_device,
            candidate_tracks=args.candidate_tracks,
            compact=args.compact,
            projection=projection,
            progress=emit,
        )
    if name == "cross-fit-images":
        from .image_folds import cross_fit_images

        result = cross_fit_images(
            args.prepared,
            args.model,
            args.output,
            device=args.device,
            cpu_threads=args.cpu_threads,
            progress=emit,
        )
        return {"scenes": result["training_scenes"], "output": args.output}
    if name == "train-reranker":
        from .rerank import train_reranker

        if bool(args.prepared) != bool(args.image_folds):
            raise ValueError("Use --prepared and --image-folds together, or --paper-root alone")
        return train_reranker(
            args.prepared or args.paper_root,
            args.output,
            args.cpu_threads,
            event_context=args.event_context,
            contact_timing=args.contact_timing,
            validate=args.validate,
            progress=emit,
            image_folds=args.image_folds,
        )
    if name == "rerank":
        from threadpoolctl import threadpool_limits
        from .acquisition import Acquisition
        from .config import Units
        from .io import require_columns
        from .rerank import load_reranker, rerank
        from .tracks import read_tracks

        if Path(args.output).exists():
            raise FileExistsError("Use a new output path to keep the input predictions")
        events = read_table(args.predictions)
        require_columns(events, [args.score_column], name="predictions")
        events["score"] = events[args.score_column]
        acquisition = Acquisition.load(args.acquisition) if args.acquisition else None
        if projection is not None:
            projection.check_acquisition(acquisition)
        units = acquisition.units if acquisition else Units()
        with threadpool_limits(limits=args.cpu_threads):
            raw = read_tracks(args.candidate_tracks) if args.candidate_tracks else None
            result = rerank(
                events,
                read_tracks(args.tracks),
                load_reranker(args.model),
                units,
                candidate_tracks=raw,
                projection=projection,
            )
        write_table(result, args.output)
        report = {"events": len(result), "output": args.output}
        if projection is not None:
            report["projection"] = projection.audit(result)
        return report
    if name == "prepare-training":
        from .workflow import prepare_training

        return prepare_training(
            args.project,
            args.output,
            device=args.device,
            image_prefetch=args.image_prefetch,
            cpu_threads=args.cpu_threads,
            progress=emit,
            trajectory_only=args.trajectory_only,
            fewer_trees=args.fewer_trees,
        )
    if name == "train":
        from .training import load_paper_training, fit_staged
        from .workflow import load_prepared

        stages, manifest = (
            load_paper_training(args.paper_root) if args.paper_root else load_prepared(args.prepared)
        )
        _, audit = fit_staged(
            stages,
            args.output,
            device=args.device,
            cpu_threads=args.cpu_threads,
            progress=emit,
            reuse_oof=args.reuse_oof,
            source_manifest=manifest,
            verify_paper=bool(args.paper_root),
        )
        return audit
    if name == "align-depth":
        from .event_depth import align_event_depth

        if Path(args.output).exists():
            raise FileExistsError("Use a new output path to preserve the original event depths")
        result = align_event_depth(
            read_table(args.predictions),
            model_first_plane_um=args.model_first_plane_um,
            measurement_first_plane_um=args.measurement_first_plane_um,
        )
        write_table(result, args.output)
        return {
            "events": len(result),
            "depth_shift_um": args.measurement_first_plane_um - args.model_first_plane_um,
            "output": args.output,
        }
    if name == "inspect-contacts":
        from .contact_evidence import inspect_contacts

        return inspect_contacts(args.run, args.tracks, args.output, min_score=args.min_score)
    if name == "negative-control":
        from .evaluation import negative_control
        from .io import sha256

        path = Path(args.output)
        if path.exists():
            raise FileExistsError(f"Choose a fresh JSON report path: {path}")
        report = negative_control(
            read_table(args.predictions),
            read_table(args.truth),
            frames=args.frames,
            first_frame=args.first_frame,
            thresholds=args.threshold,
            score_column=args.score_column,
        )
        report.update(predictions_sha256=sha256(args.predictions), truth_sha256=sha256(args.truth))
        write_json(report, path)
        return report
    if name == "evaluate":
        from .evaluation import event_curve, operating_point, review_budget, split_scenes

        if args.z_tolerance_um is not None and args.protocol != "3d":
            raise ValueError("--z-tolerance-um requires --protocol 3d")
        predictions, truths = split_scenes(
            read_table(args.predictions), read_table(args.truth), args.scene_column
        )
        curve, metrics = event_curve(
            predictions,
            truths,
            score_column=args.score_column,
            projected_xy=args.protocol == "projected-xy",
            frame_tolerance=args.frame_tolerance,
            xy_tolerance_um=args.xy_tolerance_um,
            z_tolerance_um=15000.0 if args.z_tolerance_um is None else args.z_tolerance_um,
        )
        if args.threshold is not None:
            metrics["locked"] = operating_point(curve, args.threshold)
        if args.review_budget:
            metrics["review_budgets"] = [review_budget(curve, n) for n in args.review_budget]
        if args.scene_column is not None:
            metrics.update(scene_column=args.scene_column, scenes=sorted(truths))
        output = Path(args.output)
        write_table(curve, output / "pr.parquet")
        write_json(metrics, output / "metrics.json")
        return metrics
    if name == "reproduce":
        from .reproduction import refit_paper, evaluate_published

        if args.reuse_scores and not args.refit:
            raise ValueError("--reuse-scores requires --refit")
        return (
            refit_paper(
                args.data,
                args.output,
                device=args.device,
                cpu_threads=args.cpu_threads,
                reuse_scores=args.reuse_scores,
                progress=emit,
            )
            if args.refit
            else evaluate_published(args.data, args.output)
        )
    if name == "review":
        from .review import create_app

        normalized_units = None
        if args.run:
            root = Path(args.run)
            args.predictions = args.predictions or str(root / "predictions.parquet")
            table = root / "tracks.parquet"
            args.tracks = args.tracks or str(table if table.is_file() else root / "tracks")
            args.workspace = args.workspace or str(root / "review")
            if (root / "run.json").exists():
                report = json.loads((root / "run.json").read_text())
                args.acquisition = args.acquisition or report.get("acquisition")
                if "normalization" in report:
                    from .physical_tracks import units_from_run

                    normalized_units = units_from_run(report)
        if not all([args.predictions, args.tracks, args.workspace]):
            raise ValueError("Supply --run or --predictions, --tracks and --workspace")
        if not 1024 <= args.port <= 65535:
            raise ValueError("Review port must be in 1024--65535")
        app = create_app(
            args.predictions,
            args.tracks,
            args.workspace,
            acquisition=args.acquisition,
            device=args.device,
            score_column=args.score_column,
            normalized_units=normalized_units,
        )
        print(f"RA3D review: http://127.0.0.1:{args.port}", flush=True)
        app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True, use_reloader=False)
        return None
    raise ValueError(f"Unsupported command: {name}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        if result is not None:
            emit(result)
    except ModuleNotFoundError as exc:
        if args.command == "inspect-optics" and exc.name == "yaml":
            print(
                "RA3D: inspect-optics needs PyYAML to read the acquisition. "
                "In the track-only environment run python -m pip install 'PyYAML>=6'.",
                file=sys.stderr,
            )
            return 2
        if exc.name not in {"torch", "skops", "PIL", "yaml", "huggingface_hub", "zstandard", "matplotlib"}:
            raise
        print(
            f"RA3D: This operation needs {exc.name}. Run 'python -m pip install .' in the RA3D "
            "source directory for the full installation. For the CPU track workflow use numeric "
            "exports with deployment.json and trees.safetensors.",
            file=sys.stderr,
        )
        return 2
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"RA3D: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
