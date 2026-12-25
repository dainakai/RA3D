import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.evaluation import event_curve, operating_point, split_scenes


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
