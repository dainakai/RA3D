"""Train and run a collision classifier from two parent detections and one later observation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ._core.matching import incremental_maximum_matching
from ._core.windows import TrackIndex
from .cascade import _positive_scores
from .config import GEOMETRY_COLUMNS, Units
from .event_neighbors import event_neighbors
from .event_projection import DepthCalibration
from .io import (
    read_table,
    require_columns,
    require_integer,
    require_unique,
    sha256,
    write_json,
    write_table,
)
from .measurement_noise import NOISE, TRAIN_SEED, perturb_measurements, perturb_with_mapping
from .rerank import development_metrics
from .tracks import read_track_input, read_tracks, write_review_tracks
from .tree_acceleration import tree_accelerator
from .triplet_delays import DELAY_RULE, DelayedVerifier, delayed_matches
from .triplet_export import NumericForest, load_export
from .triplet_motion import MOTION_LABEL, MOTION_PARAMS, MOTION_RECIPE, verification_features
from .triplet_offsets import (
    OffsetTargets,
    apply_offsets,
    fit_offsets,
    load_offsets,
    offset_targets,
    save_offsets,
)
from .triplet_onset import TripletOnset, adjust_onset
from .triplet_position import position_rows, refine_positions
from .triplet_rescorer import TripletRescorer
from .triplets import LAGS, SUPPRESSION_FRAMES, TRIPLET_IDS, _indexed_features

_SCHEMA = "ra3d.triplets.v1"
_MOTION_SCHEMA = "ra3d.triplets.v2"
_AUGMENTED_SCHEMA = "ra3d.triplets.v3"
_OFFSET_SCHEMA = "ra3d.triplets.v4"
_IDENTITY_SCHEMA = "ra3d.triplets.v5"
_DELAY_SCHEMA = "ra3d.triplets.v6"
_PARAMS = dict(
    max_iter=150,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    learning_rate=0.08,
    l2_regularization=2.0,
    early_stopping=False,
    random_state=16,
)
_LABEL = dict(frame_tolerance=0, xy_tolerance_um=80.0, z_tolerance_um=500.0)
_SELECTION = dict(
    minimum_score=0.01, frame_tolerance=SUPPRESSION_FRAMES, xy_tolerance_um=350.0, z_tolerance_um=2000.0
)
_MOTION_SELECTION = {**_SELECTION, "minimum_score": MOTION_RECIPE["fit_floor"]}
_AUGMENTATION = dict(
    seed=TRAIN_SEED,
    perturbations=NOISE,
    weights={"clean": 1.0, "diameter": 0.25, "all": 0.25},
    precise_label=_LABEL,
    precise_multiplier=3.0,
)
_AUGMENTED_RECIPE = dict(
    MOTION_RECIPE,
    parameters=dict(MOTION_PARAMS, max_iter=220, max_leaf_nodes=23),
    augmentation=_AUGMENTATION,
)
_IDENTITY_RECIPE = dict(
    parameters=_AUGMENTED_RECIPE["parameters"],
    label=MOTION_LABEL,
    target="mapped_parent_pair_and_child_at_observed_frames",
    augmentation=_AUGMENTATION,
)
_DELAY_RECIPE = dict(
    parameters=_AUGMENTED_RECIPE["parameters"],
    additional_positives=DELAY_RULE,
    additional_weight=0.25,
    combination="mean_log_odds_before_suppression",
)
_VERIFIERS = {
    _MOTION_SCHEMA: MOTION_RECIPE,
    _AUGMENTED_SCHEMA: _AUGMENTED_RECIPE,
    _OFFSET_SCHEMA: _AUGMENTED_RECIPE,
    _IDENTITY_SCHEMA: _AUGMENTED_RECIPE,
    _DELAY_SCHEMA: _AUGMENTED_RECIPE,
}
COORDINATES = ["candidate_frame", *GEOMETRY_COLUMNS]


def _check_scene(table, scene):
    for key in ("synth_seed", "scene_id"):
        if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
            raise ValueError(f"Unexpected {key} for scene {scene}")


def _source_index(mapping):
    """Share a single lookup across all lags or folds of the same measurement view."""
    source = mapping.set_index(["frame", "observed_track_id"]).source_particle_id
    if not source.index.is_unique:
        raise ValueError("identity mapping contains duplicate frame and track keys")
    return source


def _identity_matches(events, truth, source, graph):
    """Find exact mapped parent and child identities only for geometrically eligible rows."""
    verified = np.zeros(len(events), dtype=bool)
    if source.empty or not graph:
        return verified
    indices = np.array(list(graph), dtype=int)
    rows = events.iloc[indices]
    ids = []
    for track, time in zip(TRIPLET_IDS, ("parent_frame", "parent_frame", "candidate_frame"), strict=True):
        keys = pd.MultiIndex.from_arrays([rows[time], rows[track]])
        # Do not upcast large integer source IDs to float when a mapping is missing.
        locations = source.index.get_indexer(keys)
        observed = np.full(len(rows), None, dtype=object)
        valid = locations >= 0
        observed[valid] = source.to_numpy()[locations[valid]]
        ids.append(observed)
    parents = truth[["parent1_id", "parent2_id"]].to_numpy()
    children = truth.child_id.to_numpy()
    for row, small, large, child in zip(indices, *ids, strict=True):
        for target in graph[row]:
            if child == children[target] and {small, large} == set(parents[target]):
                graph[row].remove(target)
                graph[row].insert(0, target)
                verified[row] = True
                break
    return verified


def triplet_targets(events, features, truth, mapping):
    """Assign at most one positive per annotated event per lag. Identities only affect training."""
    require_integer(
        truth, ["collision_event_id", "frame", "parent1_id", "parent2_id", "child_id"], name="truth"
    )
    require_unique(truth, ["collision_event_id"], name="truth")
    require_columns(truth, GEOMETRY_COLUMNS, name="truth", finite=True)
    if truth.parent1_id.eq(truth.parent2_id).any():
        raise ValueError("Each collision needs two different parents")
    require_integer(mapping, ["frame", "observed_track_id", "source_particle_id"], name="identity mapping")
    source = _source_index(mapping)
    require_integer(events, ["candidate_frame", "parent_frame", *TRIPLET_IDS], name="triplets")
    require_columns(events, GEOMETRY_COLUMNS, name="triplets", finite=True)
    require_columns(features, ["volume_abs"], name="triplet features", finite=True)
    if not events.index.equals(features.index):
        raise ValueError("Features must correspond to the same triplet rows")
    lag = (events.candidate_frame - events.parent_frame).to_numpy()
    if not np.isin(lag, LAGS).all():
        raise ValueError("Unknown parent-to-child lag")
    result = np.zeros(len(events), dtype=np.uint8)
    volume = features.volume_abs.to_numpy()
    for distance in LAGS:
        indices = np.flatnonzero(lag == distance)
        if not len(indices):
            continue
        rows = events.iloc[indices]
        graph = event_neighbors(rows, truth, **_LABEL)
        if not graph:
            continue
        verified = _identity_matches(rows, truth, source, graph)
        # Omit isolated rows, retaining their original positional tie breaker.
        eligible = np.fromiter(graph, dtype=np.intp)
        order = np.lexsort((eligible, volume[indices[eligible]], ~verified[eligible]))
        assigned, _ = incremental_maximum_matching(eligible[order], graph)
        result[indices[list(assigned)]] = 1
    return result


def _blocked(n, pairs, owners=None):
    """Resolve all undisputed higher scores first, with a fallback for long chains."""
    blocked = np.zeros(n, dtype=bool)
    hi, lo = pairs.T
    pending = np.empty(n, dtype=bool)
    for _ in range(8):
        if not len(hi):
            break
        # Only a candidate with no remaining higher neighbor can suppress
        # its neighbors this round. A suppressed peak cannot block a third.
        pending.fill(False)
        pending[lo] = True
        blocked[lo[~pending[hi]]] = True
        unresolved = ~blocked[lo] & ~blocked[hi]
        hi, lo = hi[unresolved], lo[unresolved]
    if len(hi):
        for k in np.argsort(hi, kind="stable"):
            if not blocked[hi[k]]:
                blocked[lo[k]] = True
    if owners is not None:
        # A later winner can eliminate a neighbor in an earlier round than
        # the first winner. Recover the earliest owner in the original order.
        hi, lo = pairs.T
        winners = ~blocked[hi]
        owners[blocked] = n
        np.minimum.at(owners, lo[winners], hi[winners])
    return blocked


def _suppress(events, *, owners=None):
    """Greedy descending-score suppression across lags, including across broken IDs."""
    frame = _SELECTION["frame_tolerance"]
    xy = _SELECTION["xy_tolerance_um"]
    z = _SELECTION["z_tolerance_um"]
    positions = events[COORDINATES].to_numpy(float)
    scaled = positions / [frame, xy, xy, z]
    tree = cKDTree(scaled)
    # Squared time, radial XY and depth each contribute at most one.
    # Keep the original box search for large offsets where scaling can
    # lose more precision than the slack in the Euclidean radius.
    if np.max(np.abs(scaled), initial=0.0) < 2**17:
        pairs = tree.query_pairs(np.sqrt(3.0) * (1.0 + 1e-10), output_type="ndarray")
    else:
        pairs = tree.query_pairs(1.0 + 1e-10, p=np.inf, output_type="ndarray")
    delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
    nearby = (
        (abs(delta[:, 0]) <= frame) & (np.hypot(delta[:, 1], delta[:, 2]) <= xy) & (abs(delta[:, 3]) <= z)
    )
    pairs = pairs[nearby]
    blocked = _blocked(len(events), pairs, owners)
    return events.loc[~blocked].reset_index(drop=True)


def _probabilities(classifier, features, *, accelerator=None):
    if not len(features):
        return np.empty(0)
    if isinstance(classifier, (NumericForest, DelayedVerifier)):
        return classifier.predict_proba(features, accelerator=accelerator)[:, 1]
    if accelerator is not None:
        return _positive_scores(classifier, features, accelerator=accelerator)
    return classifier.predict_proba(features)[:, 1]


def _score(classifier, events, features, scene, calibration, units, *, accelerator=None):
    scores = _probabilities(classifier, features, accelerator=accelerator)
    above = scores >= _SELECTION["minimum_score"]
    ranked = (
        events.loc[above].assign(score=scores[above]).sort_values("score", ascending=False, kind="stable")
    )
    children = ranked.drop_duplicates(["candidate_frame", "child_track_id"])
    counts = dict(triplets=len(features), above_minimum=len(ranked), unique_children=len(children))
    return _finish(children, scene, calibration, units, counts)


def _motion_inputs(
    model,
    events,
    features,
    index,
    calibration,
    units,
    *,
    accelerator=None,
    position_fits=None,
    workers=1,
    rescorer=None,
):
    if rescorer is None:
        scores = _probabilities(model, features, accelerator=accelerator)
    else:
        scores, checked = rescorer.score(model, features, accelerator=accelerator)
    children, motion = verification_features(
        events, features, scores, index, calibration, units, position_fits=position_fits, workers=workers
    )
    counts = dict(
        triplets=len(features),
        above_minimum=int((scores >= _MOTION_SELECTION["minimum_score"]).sum()),
        unique_children=len(children),
    )
    if rescorer is not None:
        counts["rescorer"] = dict(**rescorer.manifest, rescored_triplets=checked)
    return children, motion, counts


def _rescore(
    verifier,
    inputs,
    scene,
    calibration,
    units,
    *,
    position_fits=None,
    offsets=None,
    last_frame=None,
    identity=None,
    accelerator=None,
    blend_velocity=False,
    suggest_identities=False,
    onset=None,
    index=None,
):
    children, motion, counts = inputs
    if onset is not None and (offsets is None or index is None):
        raise ValueError("Onset estimation requires learned offsets and the source trajectories")
    if list(motion) != list(verifier.feature_names_in_):
        raise ValueError("Motion verifier expects different features")
    scores = _probabilities(verifier, motion, accelerator=accelerator)
    ranked = children.assign(score=scores).sort_values("score", ascending=False, kind="stable")
    owners = np.full(len(ranked), -1, dtype=np.int64) if suggest_identities else None
    events, audit = _finish(ranked, scene, calibration, units, counts, owners=owners)
    if isinstance(verifier, DelayedVerifier):
        audit["delayed_verification"] = dict(children=len(motion), combination=_DELAY_RECIPE["combination"])
    if position_fits is not None:
        rows = position_rows(events, children)
        events, support = refine_positions(events, children, position_fits, calibration, units, rows=rows)
        if offsets is not None or identity is not None:
            retained = motion.iloc[rows]
        if offsets is None:
            audit["position_refinement"] = support
        else:
            events, audit["learned_offsets"] = apply_offsets(
                events, retained, offsets, last_frame, accelerator=accelerator, blend_velocity=blend_velocity
            )
            if onset is not None:
                events, audit["onset"] = adjust_onset(
                    events, retained, index, units, last_frame, onset, accelerator=accelerator
                )
        if identity is not None:
            # Score after selection. Neither collision ranking nor localization depends on identity.
            events["identity_score"] = _probabilities(identity, retained, accelerator=accelerator)
            audit["identity_scores"] = len(events)
            if suggest_identities:
                from .triplet_support import suggest_identities as suggest

                def score_identity(indices):
                    return _probabilities(identity, motion.iloc[indices], accelerator=accelerator)

                events, audit["identity_suggestions"] = suggest(events, ranked, owners, score_identity)
    elif offsets is not None:
        raise ValueError("Learned offsets require position fits")
    return events, audit


def _finish(children, scene, calibration, units, counts, *, owners=None):
    selected = _suppress(children, owners=owners)
    selected["candidate_id"] = [
        f"{scene}:T:{frame}:{track}"
        for frame, track in zip(selected.candidate_frame, selected.child_track_id, strict=True)
    ]
    selected["scene_id"] = scene
    selected["method"] = "triplets"
    selected["candidate_frame_raw"] = selected.candidate_frame
    selected["measurement_first_plane_um"] = float(calibration.measurement_first_plane_um)
    selected["event_origin_um"] = float(calibration.event_origin_um)
    selected["projection_spacing_um"] = float(units.slice_spacing_um)
    selected["review_rank"] = np.arange(1, len(selected) + 1)
    return selected, dict(**counts, retained=len(selected))


def _fit_arrays(matrices, targets, parameters, weights=None):
    features = pd.concat(matrices, ignore_index=True)
    labels = np.concatenate(targets)
    if len(np.unique(labels)) != 2:
        raise ValueError("Each fit needs both positive and negative triplets")
    return HistGradientBoostingClassifier(**parameters).fit(features, labels, sample_weight=weights)


def _fit(parts, parameters=_PARAMS):
    return _fit_arrays([data[1] for data in parts], [data[2] for data in parts], parameters)


@dataclass
class _MotionSample:
    features: pd.DataFrame
    targets: np.ndarray
    weights: np.ndarray | None
    offsets: OffsetTargets | None
    identities: np.ndarray | None = None
    delayed: np.ndarray | None = None

    def counts(self):
        stats = dict(children=len(self.features), positives=int(self.targets.sum()))
        if self.offsets is not None:
            stats["offset_rows"] = len(self.offsets.rows)
        if self.identities is not None:
            stats["verified_triplets"] = int(self.identities.sum())
        if self.delayed is not None:
            stats["additional_delayed"] = int(self.delayed.sum())
        return stats


def _motion_sample(inputs, truth, case, augment, learn_offsets=False, *, source=None, verify_delays=False):
    children, features, _ = inputs
    # Several nearby frames may qualify. The verifier orders them before suppression.
    graph = event_neighbors(children, truth, **MOTION_LABEL)
    targets = np.zeros(len(features), dtype=np.uint8)
    targets[list(graph)] = 1
    weights = None
    if augment:
        # Supervise the verifier by location and time alone, including on broken links.
        precise = event_neighbors(children, truth, **_AUGMENTATION["precise_label"])
        weights = np.full(len(features), _AUGMENTATION["weights"][case])
        weights[list(precise)] *= _AUGMENTATION["precise_multiplier"]
    offsets = (
        offset_targets(children, features, truth, _AUGMENTATION["weights"][case]) if learn_offsets else None
    )
    identities = None
    if source is not None:
        identities = _identity_matches(children, truth, source, graph).astype(np.uint8)
    delayed = delayed_matches(children, features, truth, targets) if verify_delays else None
    return _MotionSample(features, targets, weights, offsets, identities, delayed)


def _fit_motion(samples, augment, learn_offsets):
    cases = _AUGMENTATION["weights"] if augment else ("clean",)
    blocks = [rows[case] for case in cases for rows in samples.values() if case in rows]
    weights = np.concatenate([block.weights for block in blocks]) if augment else None
    recipe = _AUGMENTED_RECIPE if augment else MOTION_RECIPE
    verifier = _fit_arrays(
        [block.features for block in blocks],
        [block.targets for block in blocks],
        recipe["parameters"],
        weights,
    )
    if blocks[0].delayed is not None:
        # Change only the second fit. The original verifier, geometry and ID labels stay intact.
        adjusted = weights.copy()
        adjusted[np.concatenate([block.delayed for block in blocks])] *= _DELAY_RECIPE["additional_weight"]
        delayed = _fit_arrays(
            [block.features for block in blocks],
            [block.targets | block.delayed for block in blocks],
            _DELAY_RECIPE["parameters"],
            adjusted,
        )
        verifier = DelayedVerifier(verifier, delayed)
    identity = None
    if blocks[0].identities is not None:
        labels = [block.identities for block in blocks]
        if not any(y.any() for y in labels):
            raise ValueError(
                "Identity scoring requires mapped parent pairs and children in every training fit"
            )
        identity = _fit_arrays(
            [block.features for block in blocks], labels, _IDENTITY_RECIPE["parameters"], weights
        )
    return verifier, fit_offsets(blocks) if learn_offsets else None, identity


def _motion_details(samples):
    details = {}
    for scene, cases in samples.items():
        details[scene] = dict(
            **cases["clean"].counts(),
            initial_training_scenes=[key for key in samples if key != scene],
        )
        if len(cases) > 1:
            details[scene]["augmented"] = {
                case: sample.counts() for case, sample in cases.items() if case != "clean"
            }
    return details


def _training_views(scene, raw, part, calibration, units, augment, workers, mapping):
    """Construct each noisy recording only once, then reuse it across the eligible folds."""
    yield "clean", TrackIndex(raw), part[0], part[1], mapping
    if augment:
        for case in _AUGMENTATION["weights"]:
            if case == "clean":
                continue
            if mapping is not None and case == "all":
                table, view_mapping = perturb_with_mapping(raw, mapping, scene, case, seed=TRAIN_SEED)
            else:
                table = perturb_measurements(raw, scene, case, seed=TRAIN_SEED)
                view_mapping = mapping
            if table.empty:
                continue
            index = TrackIndex(table)
            events, features = _indexed_features(index, calibration, units, workers=workers)
            yield case, index, events, features, view_mapping


def _cross_fit(
    parts,
    recordings,
    training,
    truth,
    calibration,
    validate,
    progress,
    *,
    augment,
    workers,
    learn_offsets,
    mappings,
    verify_delays,
):
    """Exclude the recording being scored and, in validation, the entire outer test recording.

    A pair of omissions supplies inner-training scores for both outer folds.
    No model trained on an outer recording contributes to its predictions.
    """
    classifiers = {}
    for size in (1, 2) if validate else (1,):
        for omitted in combinations(parts, size):
            fit_scenes = [key for key in parts if key not in omitted]
            classifiers[omitted] = _fit([parts[key] for key in fit_scenes])
            if progress:
                progress(dict(stage="motion_inputs", omitted=omitted, training_scenes=fit_scenes))
    singles, full_training, nested = {}, {}, {scene: {} for scene in parts}
    for scene, part in parts.items():
        units = training[scene][1]
        views = _training_views(
            scene, recordings[scene], part, calibration, units, augment, workers, mappings.get(scene)
        )
        for case, index, events, features, view_mapping in views:
            source = _source_index(view_mapping) if view_mapping is not None else None
            for omitted, initial in classifiers.items():
                if scene not in omitted:
                    continue
                paths = [] if learn_offsets and validate and case == "clean" and len(omitted) == 1 else None
                inputs = _motion_inputs(
                    initial, events, features, index, calibration, units, position_fits=paths
                )
                sample = _motion_sample(
                    inputs,
                    truth[scene],
                    case,
                    augment,
                    learn_offsets,
                    source=source,
                    verify_delays=verify_delays,
                )
                if len(omitted) == 1:
                    if case == "clean":
                        singles[scene] = initial, inputs, paths, int(index.frames.max())
                    full_training.setdefault(scene, {})[case] = sample
                else:
                    outer = omitted[0] if scene == omitted[1] else omitted[1]
                    nested[outer].setdefault(scene, {})[case] = sample
            if progress and augment:
                progress(dict(stage="verifier_view", scene=scene, case=case, triplets=len(features)))
    del classifiers
    folds = {}
    if validate:
        for scene in parts:
            samples = nested.pop(scene)
            verifier, offsets, identity = _fit_motion(samples, augment, learn_offsets)
            initial, inputs, paths, last = singles[scene]
            result = _rescore(
                verifier,
                inputs,
                scene,
                calibration,
                training[scene][1],
                position_fits=paths,
                offsets=offsets,
                last_frame=last,
                identity=identity,
            )
            folds[scene] = result, initial, verifier, offsets, identity, _motion_details(samples)
            if progress and augment:
                progress(dict(stage="verifier_fit", omitted=scene))
    final = _fit_motion(full_training, augment, learn_offsets)
    return final, folds, _motion_details(full_training)


def _training_files(project, calibration, *, selected=None):
    from .acquisition import Acquisition
    from .workflow import load_project

    scenes = load_project(project, trajectory_only=True)
    training = {}
    owners = {}
    for scene, spec in sorted(scenes.items()):
        raw = spec.get("candidate_tracks") or spec["tracks"]
        paths = dict(raw=raw, truth=spec["truth"], mapping=spec["mapping"])
        for name in ("raw", "truth"):
            if owners.setdefault(paths[name].resolve(), scene) != scene:
                raise ValueError("Do not share observations or event truth across scenes")
        if spec["split"] == "train" and (selected is None or scene in selected):
            if not all(path.is_file() for path in paths.values()):
                raise ValueError(f"Scene {scene} requires raw tracks, exhaustive truth and a mapping table")
            if spec.get("acquisition"):
                acquisition = Acquisition.load(spec["acquisition"])
                calibration.check_acquisition(acquisition)
                units = acquisition.units
                paths["acquisition"] = spec["acquisition"]
            else:
                units = Units(**spec.get("units", {}))
            training[scene] = (paths, units)
    return training


def _supplement_inputs(detector, project, workers):
    """Verify the original training inputs before fitting an optional triplet component."""
    config = detector.config
    scenes = config["training_scenes"]
    calibration = DepthCalibration(**config["training_calibration"])
    training = _training_files(project, calibration, selected=set(scenes))
    if not scenes or list(training) != scenes:
        raise ValueError("Project is missing a training recording from the triplet model")
    for scene, (paths, units) in training.items():
        record = config["scenes"][str(scene)]
        if vars(units) != record["units"] or {k: sha256(p) for k, p in paths.items()} != record["sha256"]:
            raise ValueError(f"Scene {scene} inputs or units differ from the triplet fit")
        raw, truth, mapping = (
            read_tracks(paths["raw"]),
            read_table(paths["truth"]),
            read_table(paths["mapping"]),
        )
        for table in (raw, truth, mapping):
            _check_scene(table, scene)
        clean = _indexed_features(TrackIndex(raw), calibration, units, workers=workers)
        targets = triplet_targets(*clean, truth, mapping)
        if (
            list(clean[1]) != config["features"]
            or len(targets) != record["triplets"]
            or targets.sum() != record["positives"]
        ):
            raise ValueError(f"Scene {scene} candidate labels differ from the triplet fit")
        yield scene, units, raw, truth, mapping, (*clean, targets)


def train_triplets(
    project,
    output,
    *,
    calibration: DepthCalibration,
    cpu_threads=4,
    validate=False,
    verify_motion=False,
    augment_measurements=False,
    learn_offsets=False,
    score_identities=False,
    verify_delays=False,
    save_fold_models=False,
    progress=None,
):
    """Read training recordings only. Refit the entire classifier for each validation fold."""
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    validate = validate or save_fold_models
    score_identities = score_identities or verify_delays
    learn_offsets = learn_offsets or score_identities
    augment_measurements = augment_measurements or learn_offsets
    verify_motion = verify_motion or augment_measurements
    training = _training_files(project, calibration)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    parts, truth, details, held = {}, {}, {}, {}
    recordings = {}
    mappings = {}
    with threadpool_limits(limits=cpu_threads):
        for scene, (paths, units) in training.items():
            data = read_tracks(paths["raw"])
            labels = read_table(paths["truth"])
            mapping = read_table(paths["mapping"])
            for table in (data, labels, mapping):
                _check_scene(table, scene)
            hashes = {name: sha256(path) for name, path in paths.items()}
            if any(item["sha256"]["raw"] == hashes["raw"] for item in details.values()):
                raise ValueError("Repeated raw recording in training scenes")
            index = TrackIndex(data)
            events, features = _indexed_features(index, calibration, units, workers=cpu_threads)
            if verify_motion:
                recordings[scene] = data
            del index
            targets = triplet_targets(events, features, labels, mapping)
            if score_identities:
                if mapping.empty:
                    raise ValueError(
                        f"Scene {scene} requires a nonempty observation mapping for identity scoring"
                    )
                mappings[scene] = mapping
            parts[scene] = (events, features, targets)
            truth[scene] = labels
            details[scene] = dict(
                sha256=hashes,
                units=vars(units),
                observations=len(data),
                truth_events=len(labels),
                triplets=len(targets),
                positives=int(targets.sum()),
            )
            if progress:
                progress(dict(stage="triplets", scene=scene, **details[scene]))
            del data, mapping
        verifier = offsets = identity = None
        if verify_motion:
            (verifier, offsets, identity), folds, samples = _cross_fit(
                parts,
                recordings,
                training,
                truth,
                calibration,
                validate,
                progress,
                augment=augment_measurements,
                workers=cpu_threads,
                learn_offsets=learn_offsets,
                mappings=mappings,
                verify_delays=verify_delays,
            )
            for scene, record in samples.items():
                details[scene]["motion"] = record
            del recordings
        if validate:
            for scene, (events, features, _) in parts.items():
                other = [key for key in parts if key != scene]
                if verify_motion:
                    (held[scene], counts), initial, check, fold_offsets, fold_identity, inner = folds[scene]
                else:
                    check = fold_offsets = fold_identity = None
                    initial = _fit([parts[key] for key in other])
                    held[scene], counts = _score(
                        initial, events, features, scene, calibration, training[scene][1]
                    )
                path = write_table(held[scene], output / "folds" / f"scene{scene}.parquet")
                details[scene]["fold"] = dict(
                    training_scenes=other, predictions_sha256=sha256(path), **counts
                )
                if verify_motion:
                    details[scene]["fold"]["inner_training_scenes"] = {
                        k: [s for s in other if s != k] for k in other
                    }
                if save_fold_models:
                    # Include only inputs used for this fit. In particular, never copy the
                    # full verifier's inner folds, which would name the held-out scene.
                    records = {
                        k: {key: v for key, v in details[k].items() if key not in ("motion", "fold")}
                        for k in other
                    }
                    if verify_motion:
                        for k in other:
                            records[k]["motion"] = inner[k]
                    directory = output / "folds" / f"scene{scene}"
                    directory.mkdir()
                    _save_model(
                        directory,
                        initial,
                        check,
                        calibration,
                        project,
                        records,
                        None,
                        augment=augment_measurements,
                        offsets=fold_offsets,
                        identity=fold_identity,
                    )
                    details[scene]["fold"]["model_sha256"] = sha256(directory / "triplets.json")
                if progress:
                    progress(dict(stage="omitted", scene=scene, **counts))
        model = _fit(list(parts.values()))
        validation = development_metrics(held, truth, strict=True) if validate else None
    return _save_model(
        output,
        model,
        verifier,
        calibration,
        project,
        details,
        validation,
        augment=augment_measurements,
        offsets=offsets,
        identity=identity,
    )


def _save_model(
    output,
    model,
    verifier,
    calibration,
    project,
    details,
    validation,
    *,
    augment=False,
    offsets=None,
    identity=None,
):
    import skops.io as sio

    verify_motion = verifier is not None
    schema = _AUGMENTED_SCHEMA if augment else _MOTION_SCHEMA if verify_motion else _SCHEMA
    if offsets is not None:
        schema = _OFFSET_SCHEMA
    if identity is not None:
        schema = _IDENTITY_SCHEMA
    if isinstance(verifier, DelayedVerifier):
        schema = _DELAY_SCHEMA
    path = output / "triplets.skops"
    sio.dump(model, path)
    manifest = dict(
        schema=schema,
        sklearn_version=sklearn.__version__,
        parameters=_PARAMS,
        lags=list(LAGS),
        label=_LABEL,
        selection=_MOTION_SELECTION if verify_motion else _SELECTION,
        features=list(model.feature_names_in_),
        training_calibration=vars(calibration),
        training_scenes=list(details),
        scenes=details,
        project_sha256=sha256(project),
        weights_sha256=sha256(path),
        development=validation,
    )
    if verify_motion:
        if isinstance(verifier, DelayedVerifier):
            path = output / "delayed.skops"
            sio.dump(verifier.delayed, path)
            manifest["delayed"] = dict(recipe=_DELAY_RECIPE, weights_sha256=sha256(path))
            verifier = verifier.original
        path = output / "motion.skops"
        sio.dump(verifier, path)
        manifest["motion"] = dict(
            recipe=_VERIFIERS[schema], features=list(verifier.feature_names_in_), weights_sha256=sha256(path)
        )
    if offsets is not None:
        manifest["offsets"] = save_offsets(output, offsets)
    if identity is not None:
        path = output / "identity.skops"
        sio.dump(identity, path)
        manifest["identity"] = dict(recipe=_IDENTITY_RECIPE, weights_sha256=sha256(path))
    write_json(manifest, output / "triplets.json")
    return manifest


def _load_classifier(path, config, parameters):
    import skops.io as sio

    from .models import TRUSTED_SKLEARN_TYPES

    if sha256(path) != config.get("weights_sha256"):
        raise ValueError("Triplet model checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError("Unsupported objects in triplet model")
    classifier = sio.load(path, trusted=sorted(unknown))
    if (
        not isinstance(classifier, HistGradientBoostingClassifier)
        or list(classifier.feature_names_in_) != config.get("features")
        or list(classifier.classes_) != [0, 1]
        or any(classifier.get_params().get(k) != v for k, v in parameters.items())
    ):
        raise ValueError("Inconsistent triplet classifier or feature order")
    return classifier


class TripletDetector:
    """Load a fitted model once and reuse it on independent raw recordings."""

    @classmethod
    def from_fold(cls, root, scene, manifest, *, rescorer=None, onset_model=None):
        """Verify the omitted scene, inner exclusions, inputs and saved verifier before reuse."""
        scenes = manifest["training_scenes"]
        if scene not in scenes:
            raise ValueError(f"No training fold for scene {scene}")
        folder = Path(root) / "folds" / f"scene{scene}"
        record = manifest["scenes"][str(scene)].get("fold", {})
        others = [s for s in scenes if s != scene]
        inner = {str(s): [k for k in others if k != s] for s in others}
        if (
            record.get("training_scenes") != others
            or record.get("inner_training_scenes") != inner
            or not (folder / "triplets.json").is_file()
            or sha256(folder / "triplets.json") != record.get("model_sha256")
        ):
            raise ValueError(
                f"Missing or inconsistent saved fold for {scene}. Train with --save-fold-models."
            )
        detector = cls(folder, rescorer=rescorer, onset_model=onset_model)
        cfg = detector.config
        if (
            detector.model_sha256 != record["model_sha256"]
            or cfg["training_scenes"] != others
            or set(cfg["scenes"]) != set(inner)
            or detector.verifier is None
            or cfg["schema"] != manifest["schema"]
            or cfg["features"] != manifest["features"]
            or cfg["project_sha256"] != manifest["project_sha256"]
            or cfg["training_calibration"] != manifest["training_calibration"]
        ):
            raise ValueError("Fold model must omit the entire target recording")
        for key, fit in cfg["scenes"].items():
            if (
                fit["motion"]["initial_training_scenes"] != inner[key]
                or fit["sha256"] != manifest["scenes"][key]["sha256"]
                or fit["units"] != manifest["scenes"][key]["units"]
            ):
                raise ValueError("Unexpected verifier training inputs")
        return detector

    def __init__(self, directory, *, rescorer=None, onset_model=None):
        root = Path(directory)
        source = root / "triplets.json"
        self.model_sha256 = sha256(source)
        self.config = json.loads(source.read_text())
        schema = self.config.get("schema")
        verify_motion = isinstance(schema, str) and schema in _VERIFIERS
        expected = dict(
            schema=schema if verify_motion else _SCHEMA,
            sklearn_version=sklearn.__version__,
            parameters=_PARAMS,
            lags=list(LAGS),
            label=_LABEL,
            selection=_MOTION_SELECTION if verify_motion else _SELECTION,
        )
        if any(self.config.get(k) != v for k, v in expected.items()) or verify_motion != (
            "motion" in self.config
        ):
            raise ValueError("Incompatible triplet model, recipe or scikit-learn version")
        if (schema in (_OFFSET_SCHEMA, _IDENTITY_SCHEMA, _DELAY_SCHEMA)) != ("offsets" in self.config):
            raise ValueError("Incompatible triplet offset configuration")
        if (schema in (_IDENTITY_SCHEMA, _DELAY_SCHEMA)) != ("identity" in self.config):
            raise ValueError("Incompatible triplet identity configuration")
        if "identity" in self.config:
            identity = self.config["identity"]
            if not isinstance(identity, dict) or identity.get("recipe") != _IDENTITY_RECIPE:
                raise ValueError("Incompatible triplet identity recipe")
        if (schema == _DELAY_SCHEMA) != ("delayed" in self.config):
            raise ValueError("Incompatible triplet delay configuration")
        if "delayed" in self.config:
            delayed = self.config["delayed"]
            if not isinstance(delayed, dict) or delayed.get("recipe") != _DELAY_RECIPE:
                raise ValueError("Incompatible triplet delay recipe")
        self.deployment = None
        self.offsets = None
        self.identity = None
        self.verifier = None
        if verify_motion:
            motion = self.config["motion"]
            recipe = _VERIFIERS[schema]
            if not isinstance(motion, dict) or motion.get("recipe") != recipe:
                raise ValueError("Incompatible motion verifier recipe")
        if (root / "deployment.json").exists() or (root / "trees.safetensors").exists():
            models, self.deployment = load_export(root, self.config, self.model_sha256)
            self.classifier, self.verifier, self.offsets, self.identity = models
        else:
            if verify_motion:
                self.verifier = _load_classifier(root / "motion.skops", motion, recipe["parameters"])
                if "delayed" in self.config:
                    config = dict(delayed, features=motion["features"])
                    extra = _load_classifier(root / "delayed.skops", config, _DELAY_RECIPE["parameters"])
                    self.verifier = DelayedVerifier(self.verifier, extra)
                if "offsets" in self.config:
                    self.offsets = load_offsets(root, self.config["offsets"], motion["features"])
                if "identity" in self.config:
                    config = dict(identity, features=motion["features"])
                    self.identity = _load_classifier(
                        root / "identity.skops", config, _IDENTITY_RECIPE["parameters"]
                    )
            self.classifier = _load_classifier(root / "triplets.skops", self.config, _PARAMS)
        if sha256(source) != self.model_sha256:
            raise ValueError("Triplet configuration changed during loading")
        self.rescorer = TripletRescorer.read(rescorer, self) if rescorer is not None else None
        self.onset = TripletOnset.read(onset_model, self) if onset_model is not None else None

    def summary(self):
        """Describe the loaded fit without opening training data or processing a recording."""
        config = self.config
        flags = []
        if self.offsets is not None:
            flags.extend(["--blend-velocity", "--downrank-duplicates"])
        elif self.verifier is not None:
            flags.append("--refine-position")
        if self.identity is not None:
            flags.append("--suggest-identities")
        if isinstance(self.verifier, DelayedVerifier):
            flags.extend(["--rescorer", "--onset-model"])
        recordings = {}
        try:
            calibration = DepthCalibration(**config["training_calibration"])
            scenes = config["training_scenes"]
            if (
                not scenes
                or len(scenes) != len(config["scenes"])
                or set(map(str, scenes)) != set(config["scenes"])
            ):
                raise ValueError("Inconsistent triplet training recordings")
            for scene in scenes:
                observation = config["scenes"][str(scene)]["units"]
                if observation.keys() != vars(Units()).keys():
                    raise ValueError("Incomplete triplet training units")
                recordings.setdefault(Units(**observation), []).append(scene)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid triplet training calibration or units") from exc
        return dict(
            schema=config["schema"],
            storage="numeric" if self.deployment is not None else "skops",
            model_sha256=self.model_sha256,
            lags_frames=list(config["lags"]),
            triplet_features=len(config["features"]),
            motion_features=len(config["motion"]["features"]) if self.verifier is not None else 0,
            learned_offsets=self.offsets is not None,
            identity_scores=self.identity is not None,
            delayed_verification=isinstance(self.verifier, DelayedVerifier),
            supported_model_options=flags,
            rescorer_sha256=self.rescorer.manifest["weights_sha256"] if self.rescorer else None,
            onset_sha256=self.onset.manifest["weights_sha256"] if self.onset else None,
            training_calibration=vars(calibration),
            training_recordings=[dict(units=vars(units), scenes=ids) for units, ids in recordings.items()],
        )

    def predict(
        self,
        tracks,
        *,
        scene_id,
        calibration,
        units=Units(),
        cpu_threads=4,
        tree_device="cpu",
        refine_position=False,
        blend_velocity=False,
        suggest_identities=False,
        downrank_duplicates=False,
    ):
        """Return selected events and counts. No smoothing or hologram files are required."""
        if cpu_threads < 1:
            raise ValueError("CPU thread count must be positive")
        if blend_velocity and self.offsets is None:
            raise ValueError("--blend-velocity requires a triplet model with learned offsets (v4–v6)")
        if downrank_duplicates and self.offsets is None:
            raise ValueError("--downrank-duplicates requires learned contact offsets (v4–v6)")
        if suggest_identities and self.identity is None:
            raise ValueError("--suggest-identities requires an identity model (v5 or v6)")
        if refine_position and self.offsets is not None:
            raise ValueError(
                "This detector estimates time and position automatically. Omit --refine-position."
            )
        if refine_position and self.verifier is None:
            raise ValueError(
                "Position refinement needs a motion verifier trained with --verify-motion or --augment-measurements"
            )
        _check_scene(tracks, scene_id)
        accelerator = tree_accelerator(tree_device)
        with threadpool_limits(limits=cpu_threads):
            start = perf_counter()
            search = {} if str(tree_device) == "native" else None
            index = TrackIndex(tracks, native_motion=search is not None and self.verifier is not None)
            events, features = _indexed_features(
                index, calibration, units, workers=cpu_threads, native_search=search
            )
            if list(features) != self.config["features"]:
                raise ValueError("Triplet classifier expects different features")
            if self.verifier is None:
                events, audit = _score(
                    self.classifier, events, features, scene_id, calibration, units, accelerator=accelerator
                )
            else:
                position_fits = [] if refine_position or self.offsets is not None else None
                inputs = _motion_inputs(
                    self.classifier,
                    events,
                    features,
                    index,
                    calibration,
                    units,
                    accelerator=accelerator,
                    position_fits=position_fits,
                    workers=cpu_threads,
                    rescorer=self.rescorer,
                )
                events, audit = _rescore(
                    self.verifier,
                    inputs,
                    scene_id,
                    calibration,
                    units,
                    position_fits=position_fits,
                    offsets=self.offsets,
                    last_frame=int(index.frames.max()),
                    identity=self.identity,
                    blend_velocity=blend_velocity,
                    suggest_identities=suggest_identities,
                    onset=self.onset,
                    index=index,
                    accelerator=accelerator if self.deployment is not None and search is not None else None,
                )
            if downrank_duplicates:
                from .triplet_fusion import _downrank_duplicates

                events, audit["duplicate_ranking"] = _downrank_duplicates(events)
            audit["compute_seconds"] = perf_counter() - start
        if accelerator is not None:
            audit["tree_acceleration"] = accelerator.audit()
        if search is not None:
            audit.update(search)
        fitted_fps = sorted({record["units"]["fps"] for record in self.config["scenes"].values()})
        if units.fps not in fitted_fps:
            audit["warning"] = (
                f"Frame rate {units.fps} differs from the fitted rates {fitted_fps}. "
                "Check the frame lags and velocity scale on labeled recordings."
            )
        return events, audit


def _triplet_output(output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty output directory for triplet inference")
    return output


def infer_triplets(
    tracks,
    model,
    output,
    *,
    scene_id,
    calibration: DepthCalibration,
    units=Units(),
    cpu_threads=4,
    tree_device="cpu",
    refine_position=False,
    blend_velocity=False,
    suggest_identities=False,
    downrank_duplicates=False,
    rescorer=None,
    onset_model=None,
    compact=False,
    base_run=None,
    base_weight=1.0,
    keep_alternatives=False,
    normalization=None,
):
    """Write standalone predictions or combine them with an existing calibrated run."""
    from .triplet_fusion import check_base_weight, combine_triplets, read_base_run

    check_base_weight(base_weight)
    if base_weight != 1.0 and base_run is None:
        raise ValueError("Changing --base-weight requires --base-run")
    if keep_alternatives and base_run is None:
        raise ValueError("--keep-alternatives requires --base-run")
    if downrank_duplicates and base_run is not None:
        raise ValueError("--downrank-duplicates is for standalone detection. Omit --base-run.")
    start = perf_counter()
    output = _triplet_output(output)
    raw_hash = sha256(tracks) if Path(tracks).is_file() else None
    if base_run is not None:
        base, provenance = read_base_run(base_run, scene_id, units, raw_hash)
    cached = isinstance(model, TripletDetector)
    if cached and rescorer is not None:
        raise ValueError("Set rescorer when constructing a reusable TripletDetector")
    if cached and onset_model is not None:
        raise ValueError("Set onset_model when constructing a reusable TripletDetector")
    detector = model if cached else TripletDetector(model, rescorer=rescorer, onset_model=onset_model)
    raw, unchanged = read_track_input(tracks)
    events, audit = detector.predict(
        raw,
        scene_id=scene_id,
        calibration=calibration,
        units=units,
        cpu_threads=cpu_threads,
        tree_device=tree_device,
        refine_position=refine_position,
        blend_velocity=blend_velocity,
        suggest_identities=suggest_identities,
        downrank_duplicates=downrank_duplicates,
    )
    if base_run is not None:
        before = perf_counter()
        events, counts = combine_triplets(
            base,
            events,
            scene_id=scene_id,
            calibration=calibration,
            units=units,
            base_weight=base_weight,
            keep_alternatives=keep_alternatives,
        )
        audit["fusion"] = {**counts, **provenance, "compute_seconds": perf_counter() - before}
    return _write_triplet_run(
        events,
        audit,
        output,
        detector=detector,
        raw=raw,
        unchanged=unchanged,
        raw_hash=raw_hash,
        scene_id=scene_id,
        units=units,
        calibration=calibration,
        compact=compact,
        start=start,
        normalization=normalization,
    )


def _write_triplet_run(
    events,
    audit,
    output,
    *,
    detector,
    raw,
    unchanged,
    raw_hash,
    scene_id,
    units,
    calibration,
    compact,
    start,
    normalization=None,
):
    """Keep staged fusion, in-memory fusion and standalone review files interchangeable."""
    if not compact:
        write_review_tracks(raw, output / "tracks.parquet", unchanged=unchanged, input_sha256=raw_hash)
        write_table(events, output / "predictions.csv")
    table = write_table(events, output / "predictions.parquet")
    record = dict(
        method="combined" if "fusion" in audit else "triplets",
        scene_id=scene_id,
        model_schema=detector.config["schema"],
        model_sha256=detector.model_sha256,
        units=vars(units),
        calibration=vars(calibration),
        input_tracks_sha256=raw_hash,
        predictions_sha256=sha256(table),
        rows=len(events),
        audit=audit,
        output_mode="compact" if compact else "review",
        elapsed_seconds=perf_counter() - start,
    )
    if detector.deployment is not None:
        record["deployment"] = detector.deployment
    if normalization is not None:
        record["normalization"] = normalization
    write_json(record, output / "run.json")
    return record
