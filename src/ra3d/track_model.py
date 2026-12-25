"""A CPU collision detector for trajectories alone, with a dedicated correction and ranking model."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import sklearn
import skops.io as sio
from threadpoolctl import threadpool_limits

from ._core.features import feature_frame
from ._core.policy import temporal_mode_predictions
from ._core.ranking import percentile_score
from ._core.residual import TARGETS, correct_predictions
from .cascade import _positive_scores, describe_events, shortlist
from .config import DEVELOPMENT_SEEDS, GEOMETRY_COLUMNS, KEY_COLUMNS, STAGE1_FEATURES, STATIC_FEATURES, Units
from .features import generate_candidates, static_features, validate_candidates
from .io import read_table, require_columns, sha256, write_json, write_table
from .models import TRUSTED_SKLEARN_TYPES, load_model
from .rerank import event_features, event_targets, fit_ranker, rank_events
from .tracks import read_tracks
from .training import fit_residuals
from .workflow import _geometry_tracks

_SCHEMA = "ra3d.trajectory.v1"


def track_proposals(static, residuals, policy, scene_id):
    """Collapse frame-level static scores before fitting or applying the event model."""
    validate_candidates(static)
    require_columns(static, STATIC_FEATURES)
    require_columns(static, ["static_score"], finite=True)
    if not static.static_score.between(0, 1).all():
        raise ValueError("Static probabilities must be in [0, 1]")
    data = static.reset_index(drop=True)
    base = data.static_score.to_numpy(float)
    view = data[KEY_COLUMNS + GEOMETRY_COLUMNS].assign(static_percentile=percentile_score(base))
    selected, audit = temporal_mode_predictions(
        view,
        seed=scene_id,
        method="uncorrected_score",
        config={**policy, "score_column": "static_percentile"},
    )
    p = correct_predictions(
        selected, data, residuals, source_method="uncorrected_score", method="score", features=STATIC_FEATURES
    )
    return describe_events(p, data, base, scene_id), audit


def _report_folds(events, parts, truths):
    """Only the final ranker is cross-validated again on the cached development inputs."""
    from .evaluation import event_curve

    held = {}
    for seed, (features, _) in parts.items():
        model = fit_ranker([part for key, part in parts.items() if key != seed])
        held[seed] = rank_events(events[seed], features, model, original_score="proposal_score")
    result = {}
    for name, tables in (("static", events), ("trajectory", held)):
        curve, stats = event_curve(tables, truths)
        stats["max_f1"] = float(curve.f1.max())
        stats["per_scene_ap"] = {
            seed: event_curve({seed: table}, {seed: truths[seed]})[1]["event_ap"]
            for seed, table in tables.items()
        }
        r90 = curve[curve.recall >= 0.9]
        stats["first_at_90"] = None if r90.empty else r90.iloc[0].to_dict()
        result[name] = stats
    return result


def train_track_model(root, output, *, cpu_threads=4, validate=False, progress=None):
    """Reuse published candidate screens and train trajectory-only heads on development scenes."""
    root, output = Path(root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty model directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    base = load_model(root / "models/paper")
    recipe = base["recipe"]
    hashes = {"models/paper/model.json": sha256(root / "models/paper/model.json")}
    positives, truths, parts, events = {}, {}, {}, {}

    def source(rel):
        path = root / rel
        hashes[rel] = sha256(path)
        return path

    for seed in DEVELOPMENT_SEEDS:
        truths[seed] = read_table(source(f"labels/train/seed{seed}/collision_events.parquet"))
        positives[seed] = pd.read_parquet(
            source(f"features/train/seed{seed}/static77.parquet"),
            filters=[("identity_training_selected", "=", True)],
        )
        if positives[seed].empty:
            raise ValueError(f"No positive training examples in scene {seed}")

    def fit_offsets(seeds):
        return fit_residuals(positives, truths, seeds, recipe["residual_model"], features=STATIC_FEATURES)

    with threadpool_limits(limits=cpu_threads):
        for seed in DEVELOPMENT_SEEDS:
            static = read_table(source(f"features/train/seed{seed}/static_scored.parquet"))
            tracks = read_tracks(source(f"tracking/train/seed{seed}/smoothedtrajs.parquet"))
            if "synth_seed" in static and not static.synth_seed.eq(seed).all():
                raise ValueError(f"Unexpected scene ID for static scores in {seed}")
            residuals = fit_offsets([s for s in DEVELOPMENT_SEEDS if s != seed])
            p, _ = track_proposals(static, residuals, recipe["source_policy"], seed)
            parts[seed] = event_features(p, tracks), event_targets(p, truths[seed])
            events[seed] = p
            if progress:
                progress({"stage": "track_model", "held_out": seed, "proposals": len(p)})
            del static, tracks
        audit = _report_folds(events, parts, truths) if validate else None
        models = {
            "screen": base["stage1_model"],
            "static": base["static_model"],
            "offsets": fit_offsets(DEVELOPMENT_SEEDS),
            "ranker": fit_ranker(list(parts.values())),
        }
    path = output / "trajectory.skops"
    sio.dump(models, path)
    metadata = {
        "schema": _SCHEMA,
        "sklearn_version": sklearn.__version__,
        "sha256": sha256(path),
        "training_scenes": list(DEVELOPMENT_SEEDS),
        "training_files": hashes,
        "policy": recipe["source_policy"],
        "outside_fraction": recipe["outside_fraction"],
        "features": list(models["ranker"].feature_names_in_),
        "events": sum(len(x) for x, y in parts.values()),
        "matched": sum(int(y.sum()) for x, y in parts.values()),
        "development_conditional_on_released_static_scores": audit,
    }
    write_json(metadata, output / "trajectory.json")
    return metadata


def load_track_model(directory):
    directory = Path(directory)
    config = json.loads((directory / "trajectory.json").read_text())
    path = directory / "trajectory.skops"
    if config.get("schema") != _SCHEMA or config.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Incompatible RA3D trajectory schema or scikit-learn version")
    if sha256(path) != config["sha256"]:
        raise ValueError("Trajectory model checksum mismatch")
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= TRUSTED_SKLEARN_TYPES:
        raise ValueError(f"Unsupported trajectory model objects: {sorted(unknown - TRUSTED_SKLEARN_TYPES)}")
    models = sio.load(path, trusted=sorted(unknown))
    pairs = [
        (models["screen"], STAGE1_FEATURES),
        (models["static"], STATIC_FEATURES),
        (models["ranker"], config["features"]),
        *((models["offsets"][k], STATIC_FEATURES) for k in TARGETS),
    ]
    if any(list(model.feature_names_in_) != names for model, names in pairs):
        raise ValueError("Trajectory model feature order mismatch")
    return models, config


def predict_tracks(geometry, tracks, models, config, *, scene_id=0, units=Units(), progress=None):
    """Score an entire scene in memory. No frames or image features are read."""
    wide = generate_candidates(geometry, units)
    audit = {"wide": len(wide)}
    if wide.empty:
        return pd.DataFrame(
            columns=KEY_COLUMNS
            + GEOMETRY_COLUMNS
            + ["candidate_id", "candidate_frame_raw", "score", "proposal_score", "review_rank"]
        ), {**audit, "static": 0, "events": 0}
    score = _positive_scores(models["screen"], feature_frame(wide, STAGE1_FEATURES))
    short = shortlist(wide, score, config["outside_fraction"])
    del wide
    static = static_features(short, tracks, units=units, progress=progress)
    audit["static"] = len(static)
    static["static_score"] = _positive_scores(
        models["static"], feature_frame(static[STATIC_FEATURES], STATIC_FEATURES)
    )
    p, audit["policy"] = track_proposals(static, models["offsets"], config["policy"], scene_id)
    result = rank_events(
        p, event_features(p, tracks, units), models["ranker"], original_score="proposal_score"
    )
    result["method"] = "trajectory"
    audit["events"] = len(result)
    return result, audit


def infer_tracks(
    tracks, model, output, *, candidate_tracks=None, units=Units(), scene_id=0, cpu_threads=4, progress=None
):
    start = perf_counter()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    table = read_tracks(tracks)
    geometry = _geometry_tracks(table, candidate_tracks)
    with threadpool_limits(limits=cpu_threads):
        models, config = load_track_model(model)
        before = perf_counter()
        predictions, audit = predict_tracks(
            geometry, table, models, config, scene_id=scene_id, units=units, progress=progress
        )
        compute_time = perf_counter() - before
    write_table(table, output / "tracks.parquet")
    write_table(predictions, output / "predictions.parquet")
    write_table(predictions, output / "predictions.csv")
    record = {
        "method": "trajectory",
        "units": vars(units),
        "scene_id": scene_id,
        "model_sha256": sha256(Path(model) / "trajectory.json"),
        "candidate_track_source": "separate_input" if candidate_tracks is not None else "feature_tracks",
        "input_tracks_sha256": sha256(tracks) if Path(tracks).is_file() else None,
        "candidate_tracks_sha256": sha256(candidate_tracks)
        if candidate_tracks and Path(candidate_tracks).is_file()
        else None,
        "rows": len(predictions),
        "audit": audit,
        "compute_seconds": compute_time,
        "elapsed_seconds": perf_counter() - start,
    }
    write_json(record, output / "run.json")
    return record
