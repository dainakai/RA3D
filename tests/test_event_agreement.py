"""Repeatability of unlabelled, synchronized event lists in physical units."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from ra3d.cli import parser, run
from ra3d.config import Units
from ra3d.event_agreement import _match, compare_events
from ra3d.io import read_table, sha256, write_json, write_table


def save(root, x, *, origin=74900, scores=None, frames=None, scene=42, fps=4000, delta_z=0):
    units = Units(fps=fps)
    calibration = dict(measurement_first_plane_um=64900, event_origin_um=origin)
    n = len(x)
    events = pd.DataFrame(
        dict(
            scene_id=scene,
            review_rank=np.arange(1, n + 1),
            candidate_id=[f"{root.name}-{i}" for i in range(n)],
            candidate_frame=np.full(n, 13) if frames is None else frames,
            score=np.linspace(1, 0.7, n) if scores is None else scores,
            x_um=x,
            y_um=0.0,
            z_um=80000.0 - origin + delta_z,
            projection_spacing_um=units.slice_spacing_um,
            **calibration,
        )
    )
    record = dict(
        scene_id=scene,
        method="combined",
        units=vars(units),
        calibration=calibration,
        predictions_sha256=sha256(write_table(events, root / "predictions.parquet")),
        rows=n,
    )
    write_json(record, root / "run.json")
    return root


def compare(a, b, out, **kwargs):
    return compare_events(a, b, out, reference_origin_um=74900, other_origin_um=74900, **kwargs)


def test_registration_assignment_and_unmatched_rows(tmp_path):
    # The closest first match would strand the second reference proposal.
    a = save(tmp_path / "a", [100, 190, 500])
    b = save(tmp_path / "b", [110, 20, 800], origin=0, frames=[14, 11, 13], delta_z=500)
    out = tmp_path / "result"
    before = {p: sha256(p) for run in [a, b] for p in run.iterdir()}
    report = run(
        parser().parse_args(
            [
                "compare-events",
                "--reference",
                str(a),
                "--other",
                str(b),
                "--reference-origin-um",
                "74900",
                "--other-origin-um",
                "74900",
                "--review-budget",
                "3",
                "--output",
                str(out),
            ]
        )
    )
    assert report == json.loads((out / "agreement.json").read_text())
    assert {p: sha256(p) for p in before} == before
    assert report["paired"] == 2 and report["jaccard"] == 0.5
    assert report["other"]["depth_shift_um"] == -74900
    assert report["delta_z_um"]["median"] == 500
    assert report["xy_distance_um"]["median"] == 80
    assert report["reference"]["multiple_partners"] == 1
    assert report["other"]["without_partner"] == report["other"]["unpaired"] == 1
    paired = read_table(out / "pairs.csv")
    assert paired.other_review_rank.tolist() == [2, 1]
    assert paired.delta_frames.tolist() == [-2, 1]
    for name, expected in report["files_sha256"].items():
        assert sha256(out / name) == expected
    assert read_table(out / "other_only.csv").candidate_id.tolist() == ["b-2"]
    with pytest.raises(FileExistsError):
        compare(a, b, out, threshold=0.5)
    narrower = compare(a, b, tmp_path / "narrow", threshold=0.5, z_tolerance_um=499)
    assert narrower["paired"] == 0 and narrower["jaccard"] == 0


def test_do_not_split_ties_or_count_two_partners(tmp_path):
    a = save(tmp_path / "first", [0.0, 2.0], scores=[0.9, 0.9])
    b = save(tmp_path / "second", [1.8])
    tied = compare(a, b, tmp_path / "tied", review_budget=1)
    assert tied["reference"]["selected"] == tied["paired"] == 0
    assert tied["other"]["unpaired"] == 1
    selected = compare(a, b, tmp_path / "selected", threshold=0.9)
    assert selected["paired"] == 1 and selected["reference"]["selected"] == 2
    assert selected["reference"]["unpaired"] == 1 and selected["reference"]["without_partner"] == 0
    assert read_table(tmp_path / "selected/pairs.csv").reference_candidate_id.tolist() == ["first-1"]
    empty = save(tmp_path / "zero", [])
    neither = compare(a, empty, tmp_path / "neither", threshold=1.0)
    assert neither["jaccard"] is None and neither["xy_distance_um"] == {"n": 0}
    assert read_table(tmp_path / "neither/pairs.csv").empty


def test_reject_incompatible_runs_and_invalid_gates(tmp_path):
    a = save(tmp_path / "a", [5, 10])
    out = tmp_path / "bad"
    for name, settings in [
        ("scene", {"scene": 3}),
        ("rate", {"fps": 1200}),
        ("order", {"scores": [0.5, 0.6]}),
    ]:
        with pytest.raises(ValueError):
            compare(a, save(tmp_path / name, [1, 2], **settings), out, review_budget=2)
    for kwargs in [
        {},
        {"threshold": 0.2, "review_budget": 5},
        {"threshold": np.nan},
        {"review_budget": 0},
        {"threshold": 0, "frame_tolerance": -1},
        {"threshold": 0, "xy_tolerance_um": 0},
        {"threshold": 0, "z_tolerance_um": np.inf},
    ]:
        with pytest.raises(ValueError):
            compare(a, a, out, **kwargs)
    (a / "predictions.parquet").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        compare(a, a, out, threshold=0)
    assert not out.exists()


def test_exact_frames_and_sparse_matches_against_dense_assignment():
    rng = np.random.default_rng(2516)

    def events(n):
        return pd.DataFrame(
            dict(
                candidate_frame=2**54 + rng.integers(0, 5, n),
                x_um=rng.uniform(0, 150, n),
                y_um=rng.uniform(0, 150, n),
                z_um=rng.uniform(0, 1200, n),
            )
        )

    for k in range(20):
        a, b = events(15), events(20)
        tol = k % 3
        i, j = _match(a, b, tol, 100.0, 500.0)
        dt, dx, dy, dz = [
            a[c].to_numpy()[:, None] - b[c].to_numpy() for c in ["candidate_frame", "x_um", "y_um", "z_um"]
        ]
        xy = np.hypot(dx, dy)
        legal = (abs(dt) <= tol) & (xy <= 100) & (abs(dz) <= 500)
        cost = (dt / max(1, tol)) ** 2 + (xy / 100) ** 2 + (dz / 500) ** 2
        r, c = linear_sum_assignment(np.where(legal, cost, 1000.0))
        ok = legal[r, c]
        assert len(i) == len(set(j)) == ok.sum() and legal[i, j].all()
        assert cost[i, j].sum() == pytest.approx(cost[r[ok], c[ok]].sum())
