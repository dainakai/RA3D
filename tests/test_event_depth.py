"""Changing the first plane affects the depth origin, never the review order or raw evidence."""

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import main
from ra3d.evaluation import event_curve
from ra3d.event_depth import align_event_depth
from ra3d.rerank import rerank


def sample():
    return pd.DataFrame(
        dict(
            candidate_id=["42:1:2:12", "42:3:4:24"],
            candidate_frame=[12, 23],
            score=[0.95, 0.77],
            x_um=[125.0, 140.0],
            y_um=[50.0, 60.0],
            z_um_raw=[8600.0, 24100.0],
            z_um_before_refinement=[-1550.0, 14020.0],
            z_um=[-1500.0, 14000.0],
            synth_seed=[42, 42],
        )
    )


@pytest.mark.parametrize("shift", [10000.0, -2500.5, 0.0])
def test_translate_only_model_estimates(shift):
    p = sample()
    args = dict(model_first_plane_um=64900, measurement_first_plane_um=64900 + shift)
    q = align_event_depth(p, **args)
    for k in ("z_um", "z_um_before_refinement"):
        np.testing.assert_array_equal(q[k], p[k] + shift)
        np.testing.assert_array_equal(q["model_" + k], p[k])
    pd.testing.assert_frame_equal(
        q[p.columns.drop(["z_um", "z_um_before_refinement"])],
        p.drop(columns=["z_um", "z_um_before_refinement"]),
    )
    pd.testing.assert_frame_equal(p, sample())
    assert q.depth_shift_um.eq(shift).all()
    with pytest.raises(ValueError, match="already"):
        align_event_depth(q, **args)
    with pytest.raises(ValueError, match="before aligning"):
        rerank(q, None, None)


def test_align_depth_cli_preserves_xy_and_moves_3d_to_shared_origin(tmp_path):
    p = sample().drop(columns="z_um_before_refinement")
    src, dest = tmp_path / "a.parquet", tmp_path / "b.parquet"
    p.to_parquet(src, index=False)
    argv = [
        "align-depth",
        "--predictions",
        str(src),
        "--output",
        str(dest),
        "--model-first-plane-um",
        "64900",
        "--measurement-first-plane-um",
        "74900",
    ]
    assert main(argv) == 0
    assert main(argv) == 2
    q = pd.read_parquet(dest)
    truth = pd.DataFrame({"frame": [12, 23], "x_um": [125, 140], "y_um": [50, 60], "z_um": [8500, 24000]})

    def ap(table, xy):
        return event_curve({42: table}, {42: truth}, projected_xy=xy, z_tolerance_um=500)[1]["event_ap"]

    assert ap(p, True) == ap(q, True) == 1.0
    assert ap(p, False) == 0.0 and ap(q, False) == 1.0
    assert "model_z_um_before_refinement" not in q


def test_alignment_rejects_bad_origins_and_mixed_scenes():
    with pytest.raises(ValueError, match="finite"):
        align_event_depth(sample(), model_first_plane_um=float("nan"), measurement_first_plane_um=64900)
    with pytest.raises(ValueError, match="one acquisition"):
        align_event_depth(
            sample().assign(synth_seed=[1, 2]), model_first_plane_um=64900, measurement_first_plane_um=74900
        )


def test_compare_depth_on_same_matches_and_unattainable_recall():
    from pathlib import Path
    import runpy

    compare = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "audit_event_depth.py"))["compare"]
    p = align_event_depth(sample(), model_first_plane_um=64900, measurement_first_plane_um=74900)
    truth = pd.DataFrame({"frame": [12, 23], "x_um": [125, 140], "y_um": [50, 60], "z_um": [8500, 24000]})
    m = compare({42: p}, {42: truth})
    assert m["cutoff"]["matched_events"] == 2
    assert m["original"]["median_z_error_um"] == -10000.0
    assert m["aligned"]["median_abs_z_error_um"] == 0.0
    assert m["original"]["strict_3d_ap"] == 0.0 and m["aligned"]["strict_3d_ap"] == 1.0
    partial = compare({42: p.iloc[:1]}, {42: truth})
    assert partial["cutoff"] is None and partial["aligned"]["median_z_error_um"] is None
    with pytest.raises(ValueError, match="Inconsistent"):
        compare({42: p.assign(depth_shift_um=123)}, {42: truth})
    with pytest.raises(ValueError, match="Unexpected"):
        compare({43: p}, {43: truth})
