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
    assert not Path("out/localization.json").exists() and not Path("out/pairs.parquet").exists()
    with pytest.raises(FileExistsError):
        compare()


def test_common_depth_is_inclusive_and_only_partitions_truth_after_matching(compare):
    truth = pd.read_csv("truth.csv")
    truth["z_um"] = [-1, 500]
    truth.to_csv("truth.csv", index=False)
    compare(
        "--run",
        "second",
        "b.csv",
        "0.8",
        "--common-depth-um",
        "0",
        "500",
        "--review-budget",
        "0",
        "1",
        "3",
    )
    result = json.loads(Path("out/summary.json").read_text())
    assert result["common_depth_um"] == [0, 500]
    depth = pd.read_csv("out/depth.csv").set_index(["method", "protocol", "selection", "region"])
    # The top reference candidate at predicted z=0 matches a truth just outside the overlap.
    front = depth.loc["first", "strict", "budget_1", "front"]
    assert front.shared == front.matched_events == front.truth_events == 1
    inside = depth.loc["second", "strict", "budget_1", "inside"]
    assert inside.gained == inside.recall == inside.matched_events == 1
    assert depth.loc[("second", "strict", "budget_1", "outside"), "lost"] == 1
    assert pd.isna(depth.loc[("first", "strict", "fixed", "back"), "recall"])
    assert depth.loc[("second", "strict", "budget_0", "inside"), "recall"] == 0
    assert depth.loc[("second", "strict", "budget_3", "inside"), "shared"] == 1
    flags = pd.read_parquet("out/events.parquet")
    assert flags.truth_z_um.eq(500).equals(flags.inside_common_depth)


def test_score_interval_preserves_file_rows_and_uses_scored_duration(compare):
    p = pd.read_parquet("a.parquet")
    p["candidate_frame"] = [4, 5, 6]
    p.index = [50, 63, 81]
    p.to_parquet("a.parquet")
    truth = pd.read_csv("truth.csv")
    truth["frame"] = [4, 5]
    truth.to_csv("truth.csv", index=False)
    compare("--score-frames", "5", "6", "--review-budget", "1", "--localization")
    result = json.loads(Path("out/summary.json").read_text())
    assert result["score_frames"] == {"first": 5, "stop": 6, "frames": 1}
    assert result["frames"] == 20 and result["truth"] == 1
    assert result["methods"]["first"]["recording_proposals"] == 3
    assert result["methods"]["first"]["proposals"] == 1
    assert pd.read_parquet("out/pairs.parquet").prediction_row.tolist() == [1]
    points = pd.read_csv("out/points.csv")
    assert points.loc[points.selection.eq("budget_1"), "reviews_per_1000_frames"].eq(1000).all()


@pytest.mark.parametrize(
    "opts",
    [
        ("--score-frames", "0", "21"),
        ("--score-frames", "4", "4"),
        ("--score-frames", "6", "10"),
        ("--common-depth-um", "nan", "500"),
        ("--common-depth-um", "1", "0"),
        ("--common-depth-um", "1", "inf"),
        ("--negative-control", "--common-depth-um", "0", "20"),
    ],
)
def test_invalid_contact_subgroups_fail_without_output(compare, opts):
    with pytest.raises(SystemExit):
        compare(*opts)
    assert not Path("out").exists()


def test_localization_uses_projected_matches_and_common_truth_per_selection(compare):
    compare("--run", "second", "b.csv", "0.8", "--review-budget", "0", "2", "3", "--localization")
    report = json.loads(Path("out/localization.json").read_text())
    assert report["gate"] == "projected" and report["panel"] == ["first", "second"]
    by = report["selections"]
    assert by["fixed"]["shared"] == 0 and by["fixed"]["common"]["first"]["dz_um"] is None
    assert by["budget_0"]["methods"]["second"]["matches"] == 0
    assert by["budget_2"]["methods"]["first"]["matches"] == 1
    assert by["budget_3"]["shared"] == 2
    stats = by["budget_3"]["common"]["first"]
    assert stats["over_500_um"] == 1 and stats["over_5000_um"] == 0
    assert stats["dz_um"]["mean_abs"] == 250.5
    assert stats["dz_um"]["p95_abs"] == pytest.approx(475.95)
    pairs = pd.read_parquet("out/pairs.parquet")
    shared = pairs[pairs.shared_panel]
    assert len(shared) == 4 and shared.selection.eq("budget_3").all()
    assert shared[shared.method == "second"].prediction_row.tolist() == [0, 1]
    assert shared[shared.method == "first"].dz_um.tolist() == [0.0, 501.0]


def test_localization_signed_errors_and_subset_include_only_requested_methods(compare):
    p = pd.read_parquet("a.parquet").iloc[[1, 0]].copy()
    p["candidate_frame"] = [7, 3]
    p["x_um"] += 3
    p["y_um"] += 4
    p["z_um"] = [-5000, -5001]
    p.to_parquet("a.parquet")
    compare("--run", "second", "b.csv", "0.8", "--review-budget", "2", "--localization", "first")
    points = json.loads(Path("out/localization.json").read_text())["selections"]
    assert points["fixed"]["common"]["first"]["dt_frames"]["median"] == -2
    assert points["fixed"]["common"]["first"]["xy_um"]["median"] == 5
    assert points["fixed"]["common"]["first"]["dz_um"]["median"] == -5001
    assert points["budget_2"]["common"]["first"]["over_5000_um"] == 1
    assert "second" in points["fixed"]["methods"] and "second" not in points["fixed"]["common"]
    pairs = pd.read_parquet("out/pairs.parquet")
    assert pairs.method.eq("first").equals(pairs.shared_panel)
    assert pairs[pairs.shared_panel].prediction_row.tolist() == [1, 1, 0]


def test_localization_reassigns_earlier_candidate_at_larger_budget(compare):
    t = pd.read_csv("truth.csv").assign(x_um=[0, 350])
    t.to_csv("truth.csv", index=False)
    p = pd.read_parquet("a.parquet").iloc[:2].assign(x_um=[150, -250], z_um=0)
    p.to_parquet("a.parquet")
    compare("--review-budget", "2", "--localization")
    pairs = pd.read_parquet("out/pairs.parquet")
    assert list(zip(pairs.selection, pairs.collision_event_id, pairs.prediction_row)) == [
        ("fixed", 10, 0),
        ("budget_2", 10, 1),
        ("budget_2", 11, 0),
    ]


def test_localization_rejects_unknown_names_duplicates_and_negative_control(compare):
    for args in [("other",), ("first", "first")]:
        with pytest.raises(SystemExit):
            compare("--localization", *args)
    with pytest.raises(SystemExit):
        compare("--negative-control", "--localization")
    assert not Path("out").exists()


def test_localization_empty_predictions(compare):
    pd.read_parquet("a.parquet").iloc[:0].to_parquet("a.parquet")
    compare("--localization")
    report = json.loads(Path("out/localization.json").read_text())["selections"]["fixed"]
    assert report["shared"] == 0 and report["methods"]["first"]["xy_um"] is None
    assert pd.read_parquet("out/pairs.parquet").empty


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
