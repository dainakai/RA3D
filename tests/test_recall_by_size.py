"""Never re-use a prediction in multiple size bins or count an unobserved event twice."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/recall_by_size.py"))
match_scene, summarize = api["match_scene"], api["summarize"]


def data():
    pred = pd.DataFrame(
        dict(
            candidate_frame=[9, 9, 9],
            score=[0.9, 0.5, 0.5],
            x_um=[150.0, -250.0, 1500.0],
            y_um=0.0,
            z_um=0.0,
            synth_seed=1,
        )
    )
    truth = pd.DataFrame(
        dict(
            collision_event_id=[8, 9, 10],
            frame=9,
            x_um=[0.0, 350.0, 1500.0],
            y_um=0.0,
            z_um=[0.0, 0.0, 5000.0],
            parent1_diameter_um=[75.0, 60.0, 200.0],
            parent2_diameter_um=[49.0, 50.0, 260.0],
        )
    )
    return pred, truth


def test_global_assignment_before_binning_and_inclusive_cutoff():
    pred, truth = data()
    rows, info = match_scene(1, pred, truth, 0.9)
    summary = summarize(rows, {1: info}, [50, 75, 200])
    assert [b["truth"] for b in summary["bins"]] == [1, 1, 0, 1]
    assert [b["projected_selected"]["matches"] for b in summary["bins"]] == [1, 0, 0, 0]
    assert summary["bins"][2]["projected_all"]["recall"] is None
    assert summary["overall"]["projected_all"]["matches"] == 3  # requires reassignment
    assert summary["overall"]["strict_all"]["matches"] == 0  # last hit fails depth
    assert "unmatched" not in summary["bins"][0]["projected_selected"]
    all_rows, counts = match_scene(1, pred, truth, 0.5)
    assert counts["selected"] == 3
    assert all_rows.projected_selected.all()
    assert summarize(all_rows, {1: counts})["overall"]["strict_selected"]["unmatched"] == 3


def test_zero_reviews_and_empty_scene():
    pred, truth = data()
    rows, counts = match_scene(1, pred.iloc[:0], truth, 0.1)
    assert summarize(rows, {1: counts})["overall"]["projected_all"]["recall"] == 0
    empty, extra = match_scene(1, pred, truth.iloc[:0], 0.1)
    assert empty.empty and extra["selected"] == 3
    with pytest.raises(ValueError, match="annotated event"):
        summarize(empty, {1: extra})


def test_guard_against_bad_inputs():
    pred, truth = data()
    with pytest.raises(ValueError, match="synth_seed"):
        match_scene(2, pred, truth, 0.1)
    with pytest.raises(ValueError, match="finite score"):
        match_scene(1, pred, truth, np.nan)
    with pytest.raises(ValueError, match="duplicate"):
        match_scene(1, pred, truth.assign(collision_event_id=1), 0.1)
    with pytest.raises(ValueError, match="positive"):
        match_scene(1, pred, truth.assign(parent2_diameter_um=0.0), 0.1)
    with pytest.raises(ValueError, match="nonfinite"):
        match_scene(1, pred.assign(z_um=np.nan), truth, 0.1)
    rows, info = match_scene(1, pred, truth, 0.1)
    for edges in [[0, 25], [50, 50], [-1, 0], [np.nan], [200, 100], []]:
        with pytest.raises(ValueError, match="increasing"):
            summarize(rows, {1: info}, edges)


def test_combined_cutoff_without_diameter_annotations_preserves_global_counts():
    pred, truth = data()
    all_rows, full = match_scene(1, pred, truth, 0.5)
    without_sizes = truth.drop(columns=api["DIAMETERS"])
    rows, info = match_scene(1, pred, without_sizes, 0.5, include_sizes=False)
    assert "smaller_parent_um" not in rows
    stats = summarize(rows, {1: info})
    assert stats["bins"] is None
    assert stats["overall"] == summarize(all_rows, {1: full})["overall"]
    with pytest.raises(ValueError, match="missing"):
        match_scene(1, pred, without_sizes, 0.5)


def test_pooled_cutoff_matches_event_curve_including_cross_scene_ties():
    from ra3d.evaluation import event_curve, review_budget

    pred, truth = data()
    scenes = {1: pred, 2: pred.assign(synth_seed=2), 3: pred.iloc[:0]}
    curve, _ = event_curve(scenes, dict.fromkeys(scenes, truth))
    for budget in (0, 1, 2, 3, 5, 6, 7):
        point = api["pooled_cutoff"](scenes.values(), budget)
        ref = review_budget(curve, budget)
        assert point == {key: ref[key] for key in point}
        rows, info = match_scene(1, pred, truth, point["threshold"])
        assert info["selected"] * 2 == ref["predicted_events"]
        assert rows.projected_selected.sum() * 2 == ref["matched_events"]
    assert api["pooled_cutoff"]([pred.iloc[:0]], 1)["threshold"] is None
    with pytest.raises(ValueError, match="recording"):
        api["pooled_cutoff"]([], 1)
    with pytest.raises(ValueError, match="nonnegative"):
        api["pooled_cutoff"]([pred], -1)
    with pytest.raises(ValueError, match="nonfinite"):
        api["pooled_cutoff"]([pred.assign(score=np.nan)], 2)


def test_pooled_and_fixed_cutoff_cli(tmp_path, monkeypatch):
    pred, truth = data()
    for s in (1, 2):
        pred.assign(synth_seed=s).to_parquet(tmp_path / f"pred{s}.parquet", index=False)
    truth.to_csv(tmp_path / "truth.csv", index=False)
    monkeypatch.chdir(tmp_path)
    first = ["--scene", "1", "pred1.parquet", "truth.csv"]
    second = ["--scene", "2", "pred2.parquet", "truth.csv"]
    command = ["recall_by_size.py", *first, *second, "--review-budget", "5", "--output", "pooled"]
    monkeypatch.setattr(sys, "argv", command)
    api["main"]()
    report = json.loads(Path("pooled/summary.json").read_text())
    assert report.pop("review_budget") == dict(
        threshold=0.9, budget=5, unused=3, predicted_events=2, next_group_size=4
    )
    monkeypatch.setattr(sys, "argv", ["audit", *first, "0.9", *second, "0.9", "--output", "fixed"])
    api["main"]()
    assert report == json.loads(Path("fixed/summary.json").read_text())
    monkeypatch.setattr(sys, "argv", ["audit", *first, "0.9", "--review-budget", "1", "--output", "bad"])
    with pytest.raises(SystemExit):
        api["main"]()
    assert not Path("bad").exists()
