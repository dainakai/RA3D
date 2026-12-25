"""Scene-separated, maximum one-to-one event precision–recall evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core.matching import candidate_truth_adjacency
from .io import require_columns, require_integer, require_unique


def split_scenes(predictions, truths, scene_column=None):
    """Keep predictions or truth with no counterpart in the pooled denominators."""
    if scene_column is None:
        for key in ("synth_seed", "scene_id"):
            ids = [f[key] for f in (predictions, truths) if key in f]
            if ids and pd.concat(ids, ignore_index=True).nunique(dropna=False) > 1:
                raise ValueError(f"Multiple scenes in {key}. Supply --scene-column and IDs on both tables.")
        return {0: predictions}, {0: truths}

    def group(rows, name):
        require_integer(rows, [scene_column], name=name)
        return {
            int(scene): part for scene, part in rows.groupby(pd.to_numeric(rows[scene_column]), sort=False)
        }

    predicted = group(predictions, "predictions")
    actual = group(truths, "truth")
    for scene in set(predicted) | set(actual):
        predicted.setdefault(scene, predictions.iloc[:0])
        actual.setdefault(scene, truths.iloc[:0])
    return predicted, actual


def operating_point(curve, threshold):
    """Count the complete inclusive score group at a fixed, possibly unseen cutoff."""
    if threshold is None:
        return None
    if not np.isfinite(threshold):
        raise ValueError("The score cutoff must be finite")
    above = curve[curve.threshold.ge(threshold)]
    n = 0 if above.empty else int(above.iloc[-1].predicted_events)
    matched = 0 if above.empty else int(above.iloc[-1].matched_events)
    total = int(curve.iloc[-1].truth_events)
    return dict(
        threshold=float(threshold),
        predicted_events=n,
        matched_events=matched,
        truth_events=total,
        precision=matched / n if n else None,
        recall=matched / total,
        f1=2 * matched / (n + total),
    )


def review_budget(curve, budget):
    """Return the largest complete score prefix within a pooled review budget."""
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("The review budget must be a nonnegative integer")
    counts = curve.predicted_events.to_numpy()
    stop = int(np.searchsorted(counts, budget, side="right"))
    n = int(counts[stop - 1]) if stop else 0
    matched = int(curve.matched_events.iloc[stop - 1]) if n else 0
    total = int(curve.truth_events.iloc[-1])
    return dict(
        budget=int(budget),
        unused=int(budget) - n,
        next_group_size=int(counts[stop]) - n if stop < len(counts) else 0,
        threshold=float(curve.threshold.iloc[stop - 1]) if n else None,
        predicted_events=n,
        matched_events=matched,
        truth_events=total,
        unmatched_reviews=n - matched,
        precision=matched / n if n else None,
        recall=matched / total,
        f1=2 * matched / (n + total),
    )


def negative_control(predictions, truth, *, frames, thresholds, first_frame=0, score_column="score"):
    """Measure the review load for one known merger-free recording at fixed cutoffs."""
    require_columns(truth, ["frame"], name="truth")
    if len(truth):
        raise ValueError("A negative control requires empty event truth. Use evaluate for labeled contacts.")
    for key, n in (("frames", frames), ("first_frame", first_frame)):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
            raise ValueError(f"{key} must be an integer")
    if frames <= 0:
        raise ValueError("Supply a positive length for the entire negative control")
    frames, first_frame = int(frames), int(first_frame)
    stop = first_frame + frames
    if first_frame < -(2**63) or stop - 1 >= 2**63:
        raise ValueError("Recording range exceeds supported frame numbers")
    cuts = np.asarray(thresholds, dtype=np.float64)
    if cuts.ndim != 1 or not len(cuts) or not np.isfinite(cuts).all():
        raise ValueError("Supply one or more finite score cutoffs")
    require_integer(predictions, ["candidate_frame"], name="predictions")
    require_columns(predictions, [score_column], name="predictions", finite=True)
    for field in ("scene_id", "synth_seed"):
        if field in predictions and len(predictions):
            require_integer(predictions, [field], name="predictions")
            if predictions[field].nunique() != 1:
                raise ValueError("Use one recording per negative control")
    if "candidate_id" in predictions:
        require_unique(predictions, ["candidate_id"], name="predictions")
        if predictions.candidate_id.isna().any():
            raise ValueError("Missing candidate ID")
    frame = pd.to_numeric(predictions.candidate_frame)
    if len(frame) and (int(frame.min()) < first_frame or int(frame.max()) >= stop):
        raise ValueError("An event frame falls outside the declared negative control")
    score = predictions[score_column].to_numpy(float)
    points = []
    for cut in cuts:
        selected = score >= cut
        count = int(selected.sum())
        points.append(
            dict(
                threshold=float(cut),
                unmatched_reviews=count,
                reviews_per_1000_frames=count * 1000.0 / frames,
                frames_with_proposals=int(frame[selected].nunique()),
            )
        )
    return dict(
        protocol="negative_control",
        truth_events=0,
        first_frame=first_frame,
        frames=frames,
        score_column=score_column,
        total_proposals=len(predictions),
        operating_points=points,
    )


def event_curve(
    predictions: dict,
    truths: dict,
    *,
    score_column="score",
    projected_xy=True,
    frame_tolerance=5,
    xy_tolerance_um=350.0,
    z_tolerance_um=15000.0,
):
    """Pool scores across scenes, never matching events across acquisition boundaries.

    The paper's projected-XY protocol uses corrected frame/x/y and no z gate.
    Labels for training use a different, three-dimensional association rule.
    """
    if not isinstance(frame_tolerance, (int, np.integer)) or frame_tolerance < 0:
        raise ValueError("Frame tolerance must be a nonnegative integer")
    for name, value in (("XY", xy_tolerance_um), ("Z", z_tolerance_um)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} tolerance must be finite and nonnegative")
    if set(predictions) != set(truths):
        raise ValueError("Prediction and truth scene sets must match")
    total_truth = sum(len(t) for t in truths.values())
    if total_truth == 0:
        raise ValueError("Event recall/AP requires at least one truth event")
    adjacency = {}
    scored = []
    truth_to_prediction = {}
    prediction_to_truth = {}
    for scene in sorted(truths):
        pred = predictions[scene].reset_index(drop=True).copy()
        truth = truths[scene].reset_index(drop=True).copy()
        require_columns(pred, [score_column, "candidate_frame", "x_um", "y_um"], finite=True)
        require_columns(truth, ["frame", "x_um", "y_um"], finite=True)
        require_integer(pred, ["candidate_frame"])
        require_integer(truth, ["frame"])
        if "collision_event_id" not in truth:
            truth["collision_event_id"] = np.arange(len(truth))
        if projected_xy:
            pred["z_um"] = 0.0
            truth["z_um"] = 0.0
        else:
            require_columns(pred, ["z_um"], finite=True)
            require_columns(truth, ["z_um"], finite=True)
        local = candidate_truth_adjacency(
            pred,
            truth,
            frame_tolerance=frame_tolerance,
            xy_tolerance_um=xy_tolerance_um,
            z_tolerance_um=z_tolerance_um,
        )
        for index, neighbors in local.items():
            adjacency[(scene, index)] = [(scene, j) for j in neighbors]
        scored.extend((float(score), scene, i) for i, score in enumerate(pred[score_column]))
    scored.sort(key=lambda row: (-row[0], row[1], row[2]))
    rows = []
    for rank, (score, scene, index) in enumerate(scored, start=1):
        root = (scene, index)
        queue = [root]
        seen_predictions = {root}
        seen_truth = set()
        parent = {}
        endpoint = None
        for prediction in queue:
            for truth in adjacency.get(prediction, []):
                if truth in seen_truth:
                    continue
                seen_truth.add(truth)
                previous = truth_to_prediction.get(truth)
                if previous is None:
                    endpoint = (prediction, truth)
                    break
                if previous not in seen_predictions:
                    seen_predictions.add(previous)
                    parent[previous] = (prediction, truth)
                    queue.append(previous)
            if endpoint is not None:
                break
        if endpoint is not None:
            prediction, truth = endpoint
            while True:
                truth_to_prediction[truth] = prediction
                prediction_to_truth[prediction] = truth
                if prediction == root:
                    break
                prediction, truth = parent[prediction]
        if rank == len(scored) or scored[rank][0] != score:
            matched = len(truth_to_prediction)
            precision = matched / rank
            recall = matched / total_truth
            rows.append(
                {
                    "threshold": score,
                    "predicted_events": rank,
                    "matched_events": matched,
                    "truth_events": total_truth,
                    "precision": precision,
                    "recall": recall,
                    "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                }
            )
    if not rows:
        rows = [
            dict(
                threshold=1.0,
                predicted_events=0,
                matched_events=0,
                truth_events=total_truth,
                precision=1.0,
                recall=0.0,
                f1=0.0,
            )
        ]
    curve = pd.DataFrame(rows)
    recall = curve.recall.to_numpy(float)
    envelope = np.maximum.accumulate(curve.precision.to_numpy(float)[::-1])[::-1]
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * envelope))
    summary = {
        "event_ap": ap,
        "truth_events": total_truth,
        "predicted_events": len(scored),
        "maximum_recall": float(recall.max()),
        "protocol": "projected_xy" if projected_xy else "3d",
        "frame_tolerance": frame_tolerance,
        "xy_tolerance_um": xy_tolerance_um,
        "z_tolerance_um": None if projected_xy else z_tolerance_um,
        "one_to_one_matching": "maximum",
        "score_column": score_column,
    }
    for floor in [0.8, 0.9]:
        eligible = curve.loc[curve.precision >= floor]
        summary[f"operating_at_precision_{floor:.2f}"] = (
            None
            if eligible.empty
            else eligible.sort_values(["recall", "precision", "threshold"], ascending=False, kind="stable")
            .iloc[0]
            .to_dict()
        )
    return curve, summary
