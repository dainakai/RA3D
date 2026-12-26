"""Check the released aggregate tables without requiring any images or truth labels."""

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


DOCS = Path(__file__).resolve().parents[1] / "docs"


def load(name):
    return json.loads((DOCS / f"validation-{name}.json").read_text(encoding="utf-8"))


def table(name):
    return pd.read_csv(DOCS / f"validation-{name}.csv", float_precision="round_trip")


def test_evaluation_inputs_match_the_recorded_plan():
    plan, results = load("plan"), load("records")
    for key in (
        "registration_sha256",
        "registered_at",
        "ra3d",
        "holod3",
        "linker",
        "model_sha256",
        "holod3_weights_sha256",
        "settings",
        "reference",
        "packages",
    ):
        assert plan[key] == results[key]
    assert plan["localization_panels"] == results["panels"]
    assert plan["recordings"].keys() == results["recordings"].keys()
    assert set(map(int, plan["recordings"])).isdisjoint(
        plan["training_scenes"] + plan["development_controls"]
    )
    for scene, recorded in results["recordings"].items():
        expected = plan["recordings"][scene]
        assert recorded["image_set_sha256"] == expected["image_set_sha256"]
        assert recorded["truth_events"] == expected["prescribed_mergers"]
        assert recorded["particles_per_frame"] == expected["nominal_population"]
    for name in ("points", "curves", "paired", "localization", "identities"):
        path = DOCS / f"validation-{name}.csv"
        assert sha256(path.read_bytes()).hexdigest() == results["tables_sha256"][path.name]


def test_operating_points_cover_every_planned_method_and_complete_score_groups():
    plan, points, curves = load("plan"), table("points"), table("curves")
    settings = plan["settings"]
    ids = ["scene", "comparison", "method", "protocol"]
    assert not points.duplicated(ids + ["selection"]).any()
    assert not curves.duplicated(ids).any()
    assert set(curves.scene) == set(points.scene) == set(map(int, plan["recordings"]))
    assert (points.matched_events + points.unmatched_reviews == points.predicted_events).all()
    assert (points.matched_events + points.missed_events == points.truth_events).all()
    assert (curves.event_ap <= curves.maximum_recall + 1e-12).all()
    for scene, metadata in plan["recordings"].items():
        count = metadata["prescribed_mergers"]
        group = "high" if count == 2000 else "rare"
        expected = settings[group].copy()
        if group == "high":
            expected.update({k: v["threshold"] for k, v in plan["reference"].items()})
        if scene == "260745":
            expected.update(dict.fromkeys(["published", "control", "aligned"], expected[plan["standalone"]]))
        part = points[points.scene == int(scene)]
        assert part.truth_events.eq(count).all()
        for gate in settings["gates"]:
            rows = part[part.protocol == gate]
            fixed = rows[rows.selection == "fixed"]
            assert fixed.set_index("method").threshold.to_dict() == expected
            for budget in settings["budgets"][group]:
                ranked = rows[rows.selection == f"budget_{budget}"]
                assert sorted(ranked.method) == sorted(expected)
                assert ranked.budget.eq(budget).all()
                assert (ranked.predicted_events + ranked.unused == budget).all()
                assert (ranked.unused < ranked.next_group_size).all()
    assert len(points) == 3 * len(curves) == 546


def test_paired_and_identity_counts_agree_with_the_per_detector_totals():
    points = table("points")
    keys = ["scene", "selection", "protocol", "method"]
    counts = points[points.comparison == "detectors"].set_index(keys).matched_events
    for row in table("paired").itertuples():
        key = row.scene, row.selection, row.protocol
        assert row.both + row.gained + row.lost + row.neither == row.truth_events
        assert row.both + row.gained == counts[(*key, row.method)]
        assert row.both + row.lost == counts[(*key, row.reference)]
    for row in table("identities").itertuples():
        assert row.matched == counts[row.scene, row.selection, row.protocol, row.method]
        assert row.matched == (
            row.verified + row.missing_mapping + row.wrong_parents + row.wrong_child + row.wrong_both
        )
    for row in table("localization").itertuples():
        matched = counts[row.scene, f"budget_{row.budget}", "projected", row.method]
        assert matched >= row.matches >= row.over_500_um >= row.over_5000_um >= 0
        if row.support == "methods":
            assert matched == row.matches
