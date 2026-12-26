"""Temporal comparisons use the same observations and never infer missing frames."""

import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.io import sha256, write_json, write_table
from ra3d.measurement_consistency import compare_measurements


def sample():
    return pd.DataFrame(
        dict(
            frame=[0, 1, 2, 3],
            file=["a", "b", "c", "d"],
            x_um=[10, 12, 14, 16],
            y_um=[5, 5, 5, 5],
            z_um=[0, 20, 30, 60],
            rim_z_um=[8, 18, 28, 38],
            final_diameter_um=[20, 22, 24, 25],
            rim_diameter_um=[21, 21, 23, 21],
        )
    )


def compare(rows):
    return compare_measurements(rows, max_step_um=5, min_second_um=6)


def test_paired_depth_and_diameter_use_distinct_denominators():
    rows = sample().iloc[[1, 3, 0, 2]]
    before = rows.copy()
    r = compare(rows)
    pd.testing.assert_frame_equal(rows, before, check_exact=True)
    assert r["isolated_adjacent_pairs"] == 3
    depth = r["absolute_depth_second_difference_um"]
    assert depth["count"] == depth["smaller_with_rim"] == 2
    assert depth["original"]["median"] == 15
    assert depth["original"]["p95"] == pytest.approx(19.5)
    assert depth["rim"]["p99"] == 0
    diameter = r["absolute_diameter_step_um"]
    assert diameter["count"] == 3
    assert diameter["smaller_with_rim"] == diameter["larger_with_rim"] == diameter["unchanged"] == 1
    assert r == compare(rows.assign(rim_z_um=rows.rim_z_um + 74900, z_um=rows.z_um - 20000))


def test_gaps_duplicate_centers_and_short_sequences():
    rows = sample()
    rows["frame"] = [1, 2, 2**53 + 2, 2**53 + 3]
    for q in (rows, sample().iloc[:1], pd.concat([sample(), sample()])):
        r = compare(q)
        for key in ["absolute_depth_second_difference_um", "absolute_diameter_step_um"]:
            assert r[key]["count"] == 0
            assert r[key]["original"] is r[key]["rim"] is None
    assert compare(rows)["isolated_adjacent_pairs"] == 2
    assert compare(pd.concat([sample(), sample()]))["isolated_adjacent_pairs"] == 0


@pytest.mark.parametrize("competing_frame", [0, 1])
def test_distance_ratio_and_isolation_apply_in_both_directions(competing_frame):
    # Mutual step 5 µm, second neighbor at 9 µm. The 6 µm exclusion passes,
    # but the twofold separation requirement fails. At exactly 10 µm it passes.
    main = sample().iloc[:2].assign(x_um=[0, 5])
    rival = main.iloc[[competing_frame]].copy()
    rival["x_um"] = -4 if competing_frame == 0 else 9
    assert compare(pd.concat([main, rival]))["isolated_adjacent_pairs"] == 0
    rival["x_um"] = -5 if competing_frame == 0 else 10
    assert compare(pd.concat([main, rival]))["isolated_adjacent_pairs"] == 1
    rival["x_um"] = -3 if competing_frame == 0 else 3
    stationary = main.assign(x_um=0)
    assert compare(pd.concat([stationary, rival]))["isolated_adjacent_pairs"] == 0
    assert compare(main.assign(x_um=[0, 6]))["isolated_adjacent_pairs"] == 0


def test_one_way_nearest_neighbor_is_not_an_association():
    first = sample().iloc[[0, 0]].assign(x_um=[0, 25])
    second = sample().iloc[[1]].assign(x_um=1)
    r = compare_measurements(pd.concat([first, second]), max_step_um=30, min_second_um=6)
    assert r["isolated_adjacent_pairs"] == 1


def test_compare_measurements_cli_checks_input_ledger(tmp_path):
    root, out = tmp_path / "phase", tmp_path / "stats.json"
    rows = sample()
    table = write_table(rows, root / "particles_3d.csv")
    stats = pd.DataFrame(dict(frame=range(5), file=list("abcde"), n_detections=[1, 1, 1, 1, 0]))
    ledger = write_table(stats, root / "frame_stats.csv")
    manifest = write_json({"selected_frames": 5}, root / "pipeline_summary.json")
    args = parser().parse_args(
        [
            "check-measurements",
            "--particles",
            str(root),
            "--max-step-um",
            "5",
            "--min-second-um",
            "6",
            "--output",
            str(out),
        ]
    )
    result = run(args)
    assert result == json.loads(out.read_text())
    assert result["particles_sha256"] == sha256(table)
    assert result["frame_stats_sha256"] == sha256(ledger)
    assert result["pipeline_summary_sha256"] == sha256(manifest)
    assert result["selected_frames"] == 5 and result["empty_frames"] == 1
    assert result["absolute_diameter_step_um"]["count"] == 3
    with pytest.raises(FileExistsError):
        run(args)
    args.output = str(tmp_path / "another.json")
    write_table(stats.assign(n_detections=1), ledger)
    with pytest.raises(ValueError, match="frame_stats"):
        run(args)
    write_table(rows.drop(columns="rim_z_um"), table)
    with pytest.raises(ValueError, match="rim_z_um"):
        run(args)
    assert not (tmp_path / "another.json").exists()


def test_invalid_measurements_are_not_silently_excluded():
    for bad in (
        {"frame": 0.5},
        {"frame": -1},
        {"final_diameter_um": 0},
        {"rim_diameter_um": -1},
        {"z_um": np.nan},
        {"rim_z_um": np.inf},
        {"x_um": "1"},
    ):
        with pytest.raises(ValueError):
            compare(sample().assign(**bad))
    with pytest.raises(ValueError, match="max_step_um"):
        compare_measurements(sample(), max_step_um=0, min_second_um=10)
    with pytest.raises(ValueError, match="min_second_um"):
        compare_measurements(sample(), max_step_um=8, min_second_um=np.inf)
