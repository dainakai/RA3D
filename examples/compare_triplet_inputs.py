"""Test each scene-excluded triplet model on three measurements of the same recording."""

from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_triplet_identities import audit_scene, counts
from prepare_triplet_inputs import FIRST

from ra3d.config import DEVELOPMENT_SEEDS, Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.rerank import development_metrics
from ra3d.tracks import read_tracks
from ra3d.triplet_fusion import restore_triplet_order
from ra3d.triplet_model import TripletDetector
from ra3d.triplet_onset import ONSET_COLUMNS, validate_onset
from ra3d.workflow import load_project

ORIGIN = 74900.0
HISTORICAL_LIMIT = 64900.0 + 1023 * 100.0 - ORIGIN


def _load_model(root, scene, manifest, *, scenes=DEVELOPMENT_SEEDS, onset_model=None):
    if manifest.get("training_scenes") != list(scenes):
        raise ValueError("Missing or inconsistent saved fold training scene IDs")
    supplement = Path(onset_model) / "folds" / f"scene{scene}" if onset_model is not None else None
    return TripletDetector.from_fold(root, scene, manifest, onset_model=supplement)


def _projects(projects, models, source, selected):
    specs, manifests = {}, {}
    if source["first_plane_um"] != FIRST or source["event_origin_um"] != ORIGIN:
        raise ValueError("Inconsistent observation or event origins")
    for method, plane in FIRST.items():
        project = projects / f"{method}.yaml"
        specs[method] = load_project(project, trajectory_only=True)
        if sorted(specs[method]) != list(DEVELOPMENT_SEEDS):
            raise ValueError("Expected exactly the five development scenes")
        model = None
        if method in selected:
            model = json.loads((models / method / "triplets.json").read_text())
            if (
                model["training_scenes"] != list(DEVELOPMENT_SEEDS)
                or sha256(project) != model["project_sha256"]
                or model["training_calibration"] != vars(DepthCalibration(plane, ORIGIN))
                or not model.get("development")
                or not model.get("motion")
            ):
                raise ValueError(f"Expected the validated five-scene project for {method}")
            manifests[method] = model
        for scene, spec in specs[method].items():
            info = source["scenes"][str(scene)]
            arm = info["methods"][method]
            files = dict(raw=arm["raw_sha256"], truth=info["truth_sha256"], mapping=arm["mapping_sha256"])
            if model is not None:
                trained = model["scenes"][str(scene)]
                if trained["sha256"] != files or trained["units"] != vars(Units()):
                    raise ValueError(f"Changed training inputs for {method}/{scene}")
            if (
                spec["split"] != "train"
                or spec.get("candidate_tracks")
                or spec["units"] != vars(Units())
                or any(
                    sha256(spec["tracks" if name == "raw" else name]) != digest
                    for name, digest in files.items()
                )
            ):
                raise ValueError(f"Changed training measurement or truth in {method}/{scene}")
    return specs, manifests


def _hits(scene, truth, rows):
    """Divide the truth into depth ranges only after the full scene has been matched."""
    table = truth[["collision_event_id", "z_um"]].copy()
    table["scene_id"] = scene
    for key in ("projected", "strict"):
        table[key] = table.collision_event_id.isin(rows[key + "_event_id"].dropna())
    return table


def _ranges(table):
    shared = table.z_um.between(0.0, HISTORICAL_LIMIT)
    if not table.z_um.between(0.0, 102300.0).all():
        raise ValueError("Unexpected truth depth outside the calibrated reconstruction range")
    return {
        name: dict(truth=len(rows), projected=int(rows.projected.sum()), strict=int(rows.strict.sum()))
        for name, rows in [("shared", table.loc[shared]), ("beyond_historical", table.loc[~shared])]
    }


def paired_changes(tables):
    """How many true events are matched in both recordings, only one, or neither?"""
    reference = tables["published"]
    keys = ["scene_id", "collision_event_id", "z_um"]
    if reference.duplicated(keys[:2]).any() or any(
        not reference[keys].equals(t[keys]) for t in tables.values()
    ):
        raise ValueError("Compare the same unique truth events in the same order")
    shared = reference.z_um.between(0.0, HISTORICAL_LIMIT)
    report = {}
    for name, mask in (("shared", shared), ("beyond_historical", ~shared)):
        report[name] = {}
        for metric in ("projected", "strict"):
            by_pair = {}
            for before, after in combinations(FIRST, 2):
                a = tables[before].loc[mask, metric]
                b = tables[after].loc[mask, metric]
                by_pair[before + "_to_" + after] = dict(
                    both=int((a & b).sum()),
                    gained=int((~a & b).sum()),
                    lost=int((a & ~b).sum()),
                    neither=int((~a & ~b).sum()),
                )
            report[name][metric] = by_pair
    return report


def _check_replay(events, original, blend_velocity):
    """Undo optional ranking and onset changes before checking saved time, depth and rank."""
    if "rank_before_competition" in events:
        events = restore_triplet_order(events)
    if "prior_contact_frame" in events:
        validate_onset(events)
        events = events.assign(
            candidate_frame=events.prior_contact_frame,
            x_um=events.prior_contact_x_um,
            y_um=events.prior_contact_y_um,
        ).drop(columns=ONSET_COLUMNS)
    if blend_velocity:
        changed = ["x_um", "y_um", "offset_xy_weight"]
        events = events.drop(columns=changed)
        original = original.drop(columns=changed)
    pd.testing.assert_frame_equal(events, original, check_exact=True)


def compare(
    projects,
    models,
    output,
    threshold=0.5,
    cpu_threads=4,
    trained_on=None,
    *,
    blend_velocity=False,
    downrank_duplicates=False,
    onset_model=None,
    review_budgets=(),
    tree_device="cpu",
):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or cpu_threads < 1:
        raise ValueError("Choose an inclusive threshold in [0, 1] and a positive number of threads")
    review_budgets = tuple(review_budgets)
    if any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0
        for n in review_budgets
    ):
        raise ValueError("Review budgets must be nonnegative integers")
    if onset_model is not None and trained_on is None:
        raise ValueError("Specify --trained-on for the v6 fit paired with --onset-model")
    source = projects / "inputs.json"
    inputs = json.loads(source.read_text())
    selected = list(FIRST) if trained_on is None else [trained_on]
    if not set(selected) <= set(FIRST):
        raise ValueError("Unknown training source")
    specs, manifests = _projects(projects, models, inputs, selected)
    if blend_velocity and any(not item.get("offsets") for item in manifests.values()):
        raise ValueError("--blend-velocity requires models with learned contact offsets")
    if downrank_duplicates and any(not item.get("offsets") for item in manifests.values()):
        raise ValueError("--downrank-duplicates requires models with learned contact offsets")
    adjusted = blend_velocity or downrank_duplicates or onset_model is not None
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        threshold=threshold,
        first_plane_um=FIRST,
        event_origin_um=ORIGIN,
        historical_limit_um=HISTORICAL_LIMIT,
        inputs_sha256=sha256(source),
        models_sha256={name: sha256(models / name / "triplets.json") for name in selected},
        folds={},
        results={},
    )
    if tree_device != "cpu":
        report["tree_device"] = tree_device
    if blend_velocity:
        report["blend_velocity"] = True
    if downrank_duplicates:
        report["downrank_duplicates"] = True
    if onset_model is not None:
        checked = TripletDetector(models / trained_on, onset_model=onset_model)
        report["onset"] = checked.onset.manifest
    truth = {}
    validation = {trained: {} for trained in selected}
    pairs = list(product(selected, FIRST))
    predictions = {key: {} for key in pairs}
    scored = {key: [] for key in pairs}
    for scene in DEVELOPMENT_SEEDS:
        truth[scene] = read_table(specs["published"][scene]["truth"])
        detectors = {
            name: _load_model(models / name, scene, manifests[name], onset_model=onset_model)
            for name in selected
        }
        report["folds"][scene] = {}
        for target, first in FIRST.items():
            measurements = specs[target][scene]
            tracks = read_tracks(measurements["tracks"])
            mapping = read_table(measurements["mapping"])
            for trained, detector in detectors.items():
                events, audit = detector.predict(
                    tracks,
                    scene_id=scene,
                    calibration=DepthCalibration(first, ORIGIN),
                    units=Units(),
                    cpu_threads=cpu_threads,
                    blend_velocity=blend_velocity,
                    downrank_duplicates=downrank_duplicates,
                    tree_device=tree_device,
                )
                if target == trained:
                    ref = models / target / "folds" / f"scene{scene}.parquet"
                    expected = manifests[trained]["scenes"][str(scene)]["fold"]["predictions_sha256"]
                    if sha256(ref) != expected:
                        raise ValueError("Validation table changed")
                    original = read_table(ref)
                    _check_replay(events, original, blend_velocity)
                    validation[trained][scene] = original
                key = (trained, target)
                predictions[key][scene] = events
                rows = audit_scene(scene, events, truth[scene], mapping, threshold)
                scored[key].append(rows)
                dest = output / f"{trained}-on-{target}" / f"scene{scene}.parquet"
                digest = sha256(write_table(events, dest))
                report["folds"][scene].setdefault(trained, {})[target] = dict(
                    model_sha256=detector.model_sha256,
                    **(
                        {"onset_sha256": detector.onset.manifest["weights_sha256"]}
                        if onset_model is not None
                        else {}
                    ),
                    predictions_sha256=digest,
                    **({"duplicate_ranking": audit["duplicate_ranking"]} if downrank_duplicates else {}),
                    observations=len(tracks),
                    proposals=len(events),
                )
                print(scene, trained, "on", target, len(events), flush=True)
    matched = {trained: {} for trained in selected}
    for trained, target in pairs:
        key = (trained, target)
        metrics = development_metrics(predictions[key], truth, strict=True, review_budgets=review_budgets)
        if trained == target:
            reference = manifests[trained]["development"]
            saved_metrics = (
                development_metrics(validation[trained], truth, strict=True) if adjusted else metrics
            )
            for metric in ["event_ap", "strict_3d", "max_f1", "first_at_90", "predicted_events"]:
                if reference[metric] != saved_metrics[metric]:
                    raise ValueError(f"Different validation result for {trained}/{metric}")
            if adjusted:
                report.setdefault("unadjusted_validation", {})[trained] = saved_metrics
        by_truth = pd.concat(
            [
                _hits(scene, truth[scene], rows)
                for scene, rows in zip(DEVELOPMENT_SEEDS, scored[key], strict=True)
            ],
            ignore_index=True,
        )
        checks = counts(pd.concat(scored[key], ignore_index=True))
        ranges = _ranges(by_truth)
        matched[trained][target] = by_truth
        if any(
            sum(d[name] for d in ranges.values()) != checks[name]["matched"]
            for name in ("projected", "strict")
        ):
            raise ValueError("Matched events do not reconcile across depth ranges")
        report["results"].setdefault(trained, {})[target] = dict(
            metrics=metrics, selected=checks, by_depth=ranges
        )
        print(
            trained,
            "on",
            target,
            metrics["event_ap"],
            metrics["strict_3d"]["event_ap"],
            checks["reviews"],
            flush=True,
        )
    report["paired"] = {trained: paired_changes(tables) for trained, tables in matched.items()}
    write_json(report, output / "summary.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("projects", "models", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--trained-on", choices=list(FIRST), help="Evaluate just one model source on all three sets of tracks"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--tree-device", default="cpu", help="Choose cpu, native or cuda:N")
    parser.add_argument(
        "--onset-model", type=Path, help="Onset model with saved folds for the selected --trained-on fit"
    )
    parser.add_argument(
        "--blend-velocity", action="store_true", help="Blend the learned XY correction with measured travel"
    )
    parser.add_argument(
        "--downrank-duplicates", action="store_true", help="Lower the rank of nearby repeat contacts"
    )
    parser.add_argument(
        "--review-budget",
        dest="review_budgets",
        type=int,
        nargs="+",
        default=(),
        help="Count matches at each pooled review limit without splitting a group of equal scores",
    )
    compare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
