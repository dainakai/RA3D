import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.evaluation import event_curve, operating_point, review_budget, split_scenes


def tables():
    pred = pd.DataFrame(
        dict(
            scene_id=[1, 1, 2, 3],
            candidate_frame=[12, 10, 10, 10],
            x_um=[60, 0, 0, 0],
            y_um=[80, 0, 0, 0],
            z_um=[500, 0, 501, 0],
            score=[0.9, 0.2, 0.9, 0.9],
        )
    )
    truth = pd.DataFrame(dict(scene_id=[1, 2, 4], frame=[10] * 3, x_um=[0] * 3, y_um=[0] * 3, z_um=[0] * 3))
    return pred, truth


def test_pooled_strict_cli_keeps_unpaired_scenes_and_boundary_ties(tmp_path):
    pred, truth = tables()
    pred.to_csv(tmp_path / "pred.csv", index=False)
    truth.to_csv(tmp_path / "truth.csv", index=False)
    args = parser().parse_args(
        [
            "evaluate",
            "--predictions",
            str(tmp_path / "pred.csv"),
            "--truth",
            str(tmp_path / "truth.csv"),
            "--output",
            str(tmp_path / "result"),
            "--scene-column",
            "scene_id",
            "--protocol",
            "3d",
            "--frame-tolerance",
            "2",
            "--xy-tolerance-um",
            "100",
            "--z-tolerance-um",
            "500",
            "--threshold",
            "0.8",
            "--review-budget",
            "2",
            "3",
            "10",
        ]
    )
    metrics = run(args)
    assert metrics == json.loads((tmp_path / "result/metrics.json").read_text())
    assert metrics["scenes"] == [1, 2, 3, 4]
    assert metrics["truth_events"] == 3 and metrics["predicted_events"] == 4
    assert metrics["locked"] == dict(
        threshold=0.8,
        predicted_events=3,
        matched_events=1,
        truth_events=3,
        precision=1 / 3,
        recall=1 / 3,
        f1=1 / 3,
    )
    small, exact, large = metrics["review_budgets"]
    assert small["threshold"] is None and small["precision"] is None
    assert small["unused"] == 2 and small["predicted_events"] == 0 and small["next_group_size"] == 3
    assert exact["unmatched_reviews"] == 2 and exact["matched_events"] == 1
    assert exact["threshold"] == 0.9 and exact["next_group_size"] == 1 and exact["unused"] == 0
    assert large["predicted_events"] == 4 and large["unused"] == 6 and large["next_group_size"] == 0
    assert metrics["event_ap"] == pytest.approx(1 / 9)
    curve = pd.read_parquet(tmp_path / "result/pr.parquet")
    assert operating_point(curve, 0.9)["matched_events"] == 1
    assert operating_point(curve, 0.91)["precision"] is None
    assert operating_point(curve, 0.2)["predicted_events"] == 4
    args.protocol = "projected-xy"
    with pytest.raises(ValueError, match="requires --protocol 3d"):
        run(args)
    args.z_tolerance_um = None
    args.output = str(tmp_path / "projected")
    assert run(args)["locked"]["matched_events"] == 2


def test_scene_ids_are_checked_before_matching():
    pred, truth = tables()
    with pytest.raises(ValueError, match="Multiple scenes"):
        split_scenes(pred, truth)
    with pytest.raises(ValueError, match="missing"):
        split_scenes(pred, truth.drop(columns="scene_id"), "scene_id")
    with pytest.raises(ValueError, match="integers"):
        split_scenes(pred, truth.assign(scene_id=0.5), "scene_id")
    with pytest.raises(ValueError, match="nonfinite"):
        split_scenes(pred, truth.assign(scene_id=np.nan), "scene_id")
    with pytest.raises(ValueError, match="Multiple scenes"):
        split_scenes(pred.iloc[[0]], truth.iloc[[1]])


def test_zero_tolerances_empty_predictions_and_bad_inputs():
    pred, truth = tables()
    tables_by_id = split_scenes(pred.iloc[:0], truth, "scene_id")
    curve, metrics = event_curve(*tables_by_id, frame_tolerance=0, xy_tolerance_um=0, z_tolerance_um=0)
    assert metrics["event_ap"] == 0
    for size in [0, 1, np.int64(41)]:
        result = review_budget(curve, size)
        assert result["threshold"] is None and result["next_group_size"] == 0
        assert result["unused"] == size and result["recall"] == 0
    for bad in [-1, 2.5, True, "2"]:
        with pytest.raises(ValueError, match="nonnegative integer"):
            review_budget(curve, bad)
    assert operating_point(curve, 0.1)["precision"] is None
    with pytest.raises(ValueError, match="finite"):
        operating_point(curve, np.nan)
    for kwargs in [
        dict(frame_tolerance=-1),
        dict(frame_tolerance=0.5),
        dict(xy_tolerance_um=np.inf),
        dict(z_tolerance_um=-1),
    ]:
        with pytest.raises(ValueError, match="tolerance"):
            event_curve(*tables_by_id, **kwargs)


def test_development_budgets_keep_gate_counts_separate_and_default_output_unchanged():
    from ra3d.rerank import development_metrics

    pred, truth = split_scenes(*tables(), scene_column="scene_id")
    legacy = development_metrics(pred, truth, strict=True)
    report = development_metrics(pred, truth, strict=True, review_budgets=iter([2, 3, 10]))
    budgets = report.pop("review_budgets")
    assert report == legacy and "review_budgets" not in legacy
    assert [point["predicted_events"] for point in budgets["strict_3d"]] == [0, 3, 4]
    assert [point["matched_events"] for point in budgets["strict_3d"]] == [0, 1, 1]
    assert [point["matched_events"] for point in budgets["projected"]] == [0, 2, 2]
    projected = development_metrics(pred, truth, strict=False, review_budgets=[3])
    assert projected["review_budgets"] == {"projected": [budgets["projected"][1]]}


def test_negative_control_cli_reports_exposure_and_keeps_all_score_ties(tmp_path):
    pred = pd.DataFrame(dict(candidate_frame=[10, 10, 1009], score=[0.4, 0.4, 0.9], scene_id=5))
    pred.to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame(columns=["frame", "x_um"]).to_csv(tmp_path / "truth.csv", index=False)
    out = tmp_path / "report.json"
    args = parser().parse_args(
        [
            "negative-control",
            "--predictions",
            str(tmp_path / "p.csv"),
            "--truth",
            str(tmp_path / "truth.csv"),
            "--first-frame",
            "10",
            "--frames",
            "1000",
            "--threshold",
            "0.4",
            "0.91",
            "--output",
            str(out),
        ]
    )
    report = run(args)
    assert report == json.loads(out.read_text())
    assert report["total_proposals"] == 3 and report["truth_events"] == 0
    assert report["frames"] == 1000 and report["first_frame"] == 10
    assert "recall" not in report and "event_ap" not in report
    assert report["operating_points"] == [
        dict(threshold=0.4, unmatched_reviews=3, reviews_per_1000_frames=3.0, frames_with_proposals=2),
        dict(threshold=0.91, unmatched_reviews=0, reviews_per_1000_frames=0.0, frames_with_proposals=0),
    ]
    with pytest.raises(FileExistsError):
        run(args)


def test_negative_control_requires_known_zero_truth_and_valid_range():
    from ra3d.evaluation import negative_control

    pred, truth = tables()
    p, empty = pred.iloc[:2], truth.iloc[:0]
    check = dict(frames=20, thresholds=[0.2])
    assert negative_control(p, empty, **check)["operating_points"][0]["reviews_per_1000_frames"] == 100
    assert negative_control(p.iloc[:0], empty, **check)["operating_points"][0]["unmatched_reviews"] == 0
    for events, labels, changes in [
        (p, truth, {}),
        (p, pd.DataFrame(), {}),
        (pred, empty, {}),
        (p.assign(score=np.nan), empty, {}),
        (p.assign(candidate_id=["same", "same"]), empty, {}),
        (p, empty, {"frames": 0}),
        (p, empty, {"frames": 12}),
        (p, empty, {"first_frame": 11}),
        (p, empty, {"thresholds": []}),
        (p, empty, {"thresholds": [np.inf]}),
    ]:
        with pytest.raises(ValueError):
            negative_control(events, labels, **{**check, **changes})
    with pytest.raises(ValueError, match="at least one truth"):
        event_curve({1: p}, {1: empty})
