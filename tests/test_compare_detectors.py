import json
import runpy
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def compare(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.chdir(tmp_path)
    main = runpy.run_path(str(examples / "compare_detectors.py"))["main"]
    truth = pd.DataFrame(
        dict(scene_id=7, collision_event_id=[10, 11], frame=5, x_um=[0, 900], y_um=0, z_um=0)
    )
    pred = pd.DataFrame(
        dict(
            synth_seed=7,
            candidate_id=[1, 2, 3],
            candidate_frame=5,
            x_um=[0, 900, 1800],
            y_um=0,
            z_um=[0, 501, 0],
            score=[0.9, 0.6, 0.6],
        )
    )
    truth.to_csv("truth.csv", index=False)
    pred.to_parquet("a.parquet", index=False)
    pred.assign(score=[0.1, 0.8, 0.5], z_um=0).to_csv("b.csv", index=False)

    def run(*args):
        main(
            [
                "--scene-id",
                "7",
                "--frames",
                "20",
                "--truth",
                "truth.csv",
                "--run",
                "first",
                "a.parquet",
                "0.9",
                "--output",
                "out",
                *args,
            ]
        )

    return run


def test_paired_differences_and_complete_ties(compare):
    compare("--run", "second", "b.csv", "0.8", "--review-budget", "0", "2", "3")
    stats = json.loads(Path("out/summary.json").read_text())
    assert stats["reference"] == "first"
    assert (
        stats["methods"]["first"]["projected"]["event_ap"] > stats["methods"]["first"]["strict"]["event_ap"]
    )
    points = pd.read_csv("out/points.csv").set_index(["method", "selection", "protocol"])
    swap = points.loc["second", "fixed", "strict"]
    assert swap.gained == swap.lost == swap.matched_events == swap.missed_events == 1
    assert swap.unmatched_reviews == 0 and swap.reviews_per_1000_frames == 50
    tied = points.loc["first", "budget_2", "projected"]
    assert tied.unused == 1 and tied.next_group_size == 2 and tied.predicted_events == 1
    assert points.loc[("first", "budget_3", "strict"), "matched_events"] == 1
    assert points.loc[("first", "budget_3", "projected"), "matched_events"] == 2
    assert points.loc[("second", "budget_0", "strict"), "predicted_events"] == 0
    events = pd.read_parquet("out/events.parquet")
    changed = events[(events.method == "second") & (events.selection == "fixed")]
    assert changed.set_index("collision_event_id").strict_delta.to_dict() == {10: -1, 11: 1}
    with pytest.raises(FileExistsError):
        compare()


def test_negative_control_requires_explicit_mode_and_only_reports_review_load(compare):
    with pytest.raises(SystemExit):
        compare("--negative-control")
    Path("truth.csv").write_text("frame\n")
    with pytest.raises(SystemExit):
        compare()
    with pytest.raises(SystemExit):
        compare("--negative-control", "--review-budget", "2")
    compare("--negative-control")
    rows = pd.read_csv("out/points.csv")
    assert rows.unmatched_reviews.tolist() == [1] and rows.frames_with_proposals.tolist() == [1]
    assert "recall" not in rows and "event_ap" not in Path("out/summary.json").read_text()
    assert not Path("out/events.parquet").exists()


def test_reject_mixed_recordings_duplicate_names_and_orphan_frames(compare):
    with pytest.raises(SystemExit):
        compare("--run", "first", "b.csv", "0.9")
    with pytest.raises(ValueError, match="finite"):
        compare("--run", "second", "b.csv", "nan")
    for field, value, error in [
        ("synth_seed", 8, "Unexpected"),
        ("candidate_id", 1, "duplicate"),
        ("candidate_frame", 20, "outside"),
    ]:
        pd.read_csv("b.csv").assign(**{field: value}).to_csv("bad.csv", index=False)
        with pytest.raises(ValueError, match=error):
            compare("--run", "second", "bad.csv", "0.9")
    assert not Path("out").exists()


@pytest.mark.parametrize("anchor", ["candidate_frame_raw", "identity_candidate_frame"])
def test_paper_extrapolation_keeps_estimate_and_validates_observation_time(compare, anchor):
    pred = pd.read_parquet("a.parquet").iloc[:1].assign(candidate_frame=-1)
    pred.assign(**{anchor: -1}).to_parquet("a.parquet")
    with pytest.raises(ValueError, match=anchor):
        compare()
    pred.assign(**{anchor: 0}).to_parquet("a.parquet")
    pd.read_csv("truth.csv").iloc[:1].assign(frame=2).to_csv("truth.csv", index=False)
    compare()
    result = json.loads(Path("out/summary.json").read_text())["methods"]["first"]
    assert result["observation_column"] == anchor and result["extrapolated_contacts"] == 1
    assert result["projected"]["fixed"]["matched_events"] == 1
    assert result["strict"]["fixed"]["matched_events"] == 0
