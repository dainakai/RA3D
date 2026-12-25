"""Train and run a collision classifier from two parent detections and one later observation."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
import skops.io as sio
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from ._core.matching import candidate_truth_adjacency, incremental_maximum_matching
from .acquisition import Acquisition
from .config import GEOMETRY_COLUMNS, Units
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
from .models import TRUSTED_SKLEARN_TYPES
from .rerank import development_metrics
from .tracks import read_tracks
from .triplets import LAGS, TRIPLET_IDS, triplet_features
from .workflow import load_project

_SCHEMA = "ra3d.triplets.v1"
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
_SELECTION = dict(minimum_score=0.01, frame_tolerance=5, xy_tolerance_um=350.0, z_tolerance_um=2000.0)
COORDINATES = ["candidate_frame", *GEOMETRY_COLUMNS]


def _check_scene(table, scene):
    for key in ("synth_seed", "scene_id"):
        if key in table and (table[key].isna().any() or not table[key].eq(scene).all()):
            raise ValueError(f"Unexpected {key} for scene {scene}")


def _identity_matches(events, truth, mapping, graph):
    """Find exact mapped parent and child identities only for geometrically eligible rows."""
    verified = np.zeros(len(events), dtype=bool)
    if mapping.empty or not graph:
        return verified
    source = mapping.set_index(["frame", "observed_track_id"]).source_particle_id
    indices = np.array(list(graph), dtype=int)
    rows = events.iloc[indices]
    ids = []
    for track, time in zip(TRIPLET_IDS, ("parent_frame", "parent_frame", "candidate_frame"), strict=True):
        keys = pd.MultiIndex.from_arrays([rows[time], rows[track]])
        ids.append(source.reindex(keys).to_numpy())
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
    require_unique(mapping, ["frame", "observed_track_id"], name="identity mapping")
    require_integer(events, ["candidate_frame", "parent_frame", *TRIPLET_IDS], name="triplets")
    require_columns(events, GEOMETRY_COLUMNS, name="triplets", finite=True)
    require_columns(features, ["volume_abs"], name="triplet features", finite=True)
    if not events.index.equals(features.index):
        raise ValueError("Features must correspond to the same triplet rows")
    lag = (events.candidate_frame - events.parent_frame).to_numpy()
    if not np.isin(lag, LAGS).all():
        raise ValueError("Unknown parent-to-child lag")
    result = np.zeros(len(events), dtype=np.uint8)
    for distance in LAGS:
        indices = np.flatnonzero(lag == distance)
        if not len(indices):
            continue
        rows = events.iloc[indices]
        graph = candidate_truth_adjacency(rows, truth, **_LABEL)
        verified = _identity_matches(rows, truth, mapping, graph)
        order = np.lexsort((features.volume_abs.to_numpy()[indices], ~verified))
        assigned, _ = incremental_maximum_matching((i for i in order if i in graph), graph)
        result[indices[list(assigned)]] = 1
    return result


def _suppress(events):
    """Greedy descending-score suppression across lags, including across broken IDs."""
    frame = _SELECTION["frame_tolerance"]
    xy = _SELECTION["xy_tolerance_um"]
    z = _SELECTION["z_tolerance_um"]
    positions = events[COORDINATES].to_numpy(float)
    tree = cKDTree(positions / [frame, xy, xy, z])
    pairs = tree.query_pairs(1.0 + 1e-10, p=np.inf, output_type="ndarray")
    delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
    nearby = (
        (abs(delta[:, 0]) <= frame) & (np.hypot(delta[:, 1], delta[:, 2]) <= xy) & (abs(delta[:, 3]) <= z)
    )
    pairs = pairs[nearby]
    blocked = np.zeros(len(events), dtype=bool)
    for high, low in pairs[np.argsort(pairs[:, 0], kind="stable")]:
        if not blocked[high]:
            blocked[low] = True
    return events.loc[~blocked].reset_index(drop=True)


def _score(classifier, events, features, scene, calibration, units):
    scores = classifier.predict_proba(features)[:, 1] if len(features) else np.empty(0)
    above = scores >= _SELECTION["minimum_score"]
    ranked = (
        events.loc[above].assign(score=scores[above]).sort_values("score", ascending=False, kind="stable")
    )
    children = ranked.drop_duplicates(["candidate_frame", "child_track_id"])
    selected = _suppress(children)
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
    return selected, dict(
        triplets=len(features),
        above_minimum=len(ranked),
        unique_children=len(children),
        retained=len(selected),
    )


def _fit(parts):
    features = pd.concat([data[1] for data in parts], ignore_index=True)
    labels = np.concatenate([data[2] for data in parts])
    if len(np.unique(labels)) != 2:
        raise ValueError("Each fit needs both positive and negative triplets")
    return HistGradientBoostingClassifier(**_PARAMS).fit(features, labels)


def _training_files(project, calibration):
    scenes = load_project(project, trajectory_only=True)
    training = {}
    owners = {}
    for scene, spec in sorted(scenes.items()):
        raw = spec.get("candidate_tracks") or spec["tracks"]
        paths = dict(raw=raw, truth=spec["truth"], mapping=spec["mapping"])
        for name in ("raw", "truth"):
            if owners.setdefault(paths[name].resolve(), scene) != scene:
                raise ValueError("Do not share observations or event truth across scenes")
        if spec["split"] == "train":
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


def train_triplets(
    project, output, *, calibration: DepthCalibration, cpu_threads=4, validate=False, progress=None
):
    """Read training recordings only. Refit the entire classifier for each validation fold."""
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    training = _training_files(project, calibration)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    parts, truth, details, held = {}, {}, {}, {}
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
            events, features = triplet_features(data, calibration, units)
            targets = triplet_targets(events, features, labels, mapping)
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
        if validate:
            for scene, (events, features, _) in parts.items():
                other = [key for key in parts if key != scene]
                model = _fit([parts[key] for key in other])
                held[scene], counts = _score(model, events, features, scene, calibration, training[scene][1])
                path = write_table(held[scene], output / "folds" / f"scene{scene}.parquet")
                details[scene]["fold"] = dict(
                    training_scenes=other, predictions_sha256=sha256(path), **counts
                )
                if progress:
                    progress(dict(stage="omitted", scene=scene, **counts))
        model = _fit(list(parts.values()))
        validation = development_metrics(held, truth, strict=True) if validate else None
    path = output / "triplets.skops"
    sio.dump(model, path)
    manifest = dict(
        schema=_SCHEMA,
        sklearn_version=sklearn.__version__,
        parameters=_PARAMS,
        lags=list(LAGS),
        label=_LABEL,
        selection=_SELECTION,
        features=list(model.feature_names_in_),
        training_calibration=vars(calibration),
        training_scenes=list(parts),
        scenes=details,
        project_sha256=sha256(project),
        weights_sha256=sha256(path),
        development=validation,
    )
    write_json(manifest, output / "triplets.json")
    return manifest


class TripletDetector:
    """Load a fitted model once and reuse it on independent raw recordings."""

    def __init__(self, directory):
        root = Path(directory)
        source = root / "triplets.json"
        self.model_sha256 = sha256(source)
        self.config = json.loads(source.read_text())
        expected = dict(
            schema=_SCHEMA,
            sklearn_version=sklearn.__version__,
            parameters=_PARAMS,
            lags=list(LAGS),
            label=_LABEL,
            selection=_SELECTION,
        )
        if any(self.config.get(k) != v for k, v in expected.items()):
            raise ValueError("Incompatible triplet model, recipe or scikit-learn version")
        path = root / "triplets.skops"
        if sha256(path) != self.config.get("weights_sha256"):
            raise ValueError("Triplet model checksum mismatch")
        unknown = set(sio.get_untrusted_types(file=path))
        if not unknown <= TRUSTED_SKLEARN_TYPES:
            raise ValueError("Unsupported objects in triplet model")
        classifier = sio.load(path, trusted=sorted(unknown))
        if (
            not isinstance(classifier, HistGradientBoostingClassifier)
            or list(classifier.feature_names_in_) != self.config.get("features")
            or list(classifier.classes_) != [0, 1]
            or any(classifier.get_params().get(k) != v for k, v in _PARAMS.items())
            or sha256(source) != self.model_sha256
        ):
            raise ValueError("Inconsistent triplet classifier or feature order")
        self.classifier = classifier

    def predict(self, tracks, *, scene_id, calibration, units=Units(), cpu_threads=4):
        """Return selected events and counts. No smoothing or hologram files are required."""
        if cpu_threads < 1:
            raise ValueError("CPU thread count must be positive")
        _check_scene(tracks, scene_id)
        with threadpool_limits(limits=cpu_threads):
            start = perf_counter()
            events, features = triplet_features(tracks, calibration, units)
            if list(features) != self.config["features"]:
                raise ValueError("Triplet classifier expects different features")
            events, audit = _score(self.classifier, events, features, scene_id, calibration, units)
            audit["compute_seconds"] = perf_counter() - start
        fitted_fps = sorted({record["units"]["fps"] for record in self.config["scenes"].values()})
        if units.fps not in fitted_fps:
            audit["warning"] = (
                f"Frame rate {units.fps} differs from the fitted rates {fitted_fps}. "
                "Check the frame lags and velocity scale on labeled recordings."
            )
        return events, audit


def infer_triplets(
    tracks,
    model,
    output,
    *,
    scene_id,
    calibration: DepthCalibration,
    units=Units(),
    cpu_threads=4,
    compact=False,
    base_run=None,
):
    """Write standalone predictions or combine them with an existing calibrated run."""
    start = perf_counter()
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty output directory for triplet inference")
    raw_hash = sha256(tracks) if Path(tracks).is_file() else None
    if base_run is not None:
        from .triplet_fusion import combine_triplets, read_base_run

        base, provenance = read_base_run(base_run, scene_id, units, raw_hash)
    detector = model if isinstance(model, TripletDetector) else TripletDetector(model)
    raw = read_tracks(tracks)
    events, audit = detector.predict(
        raw, scene_id=scene_id, calibration=calibration, units=units, cpu_threads=cpu_threads
    )
    if base_run is not None:
        before = perf_counter()
        events, counts = combine_triplets(
            base, events, scene_id=scene_id, calibration=calibration, units=units
        )
        audit["fusion"] = {**counts, **provenance, "compute_seconds": perf_counter() - before}
    if not compact:
        write_table(raw, output / "tracks.parquet")
        write_table(events, output / "predictions.csv")
    table = write_table(events, output / "predictions.parquet")
    record = dict(
        method="triplets" if base_run is None else "combined",
        scene_id=scene_id,
        model_schema=_SCHEMA,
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
    write_json(record, output / "run.json")
    return record
