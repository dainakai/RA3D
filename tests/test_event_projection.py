"""Verify one-based slice calibration, fallback, integration and review identity."""

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import main
from ra3d.config import Units
from ra3d.event_depth import align_event_depth
from ra3d.event_projection import EventProjection
from ra3d.extended_motion import extended_event_features
from ra3d.rerank import rerank

UNITS = Units(pixel_pitch_um=5, slice_spacing_um=65)


def sample():
    # Constant pair up to 40, then a single child at the volume-weighted center.
    rows = []
    for t in range(80):
        if t in (18, 29, 53):
            continue
        if t < 40:
            rows.append((15, t, 8, 20, 11, 2))
            rows.append((32, t, 12, 20, 11, 2))
        else:
            rows.append((32, t, 10, 20, 11, 2 * np.cbrt(2.0)))
    raw = pd.DataFrame(rows, columns=["track_id", "frame", "x", "y", "z", "diameter_px"])
    events = pd.DataFrame(
        [
            dict(
                synth_seed=45,
                vanished_track_id=15,
                survivor_track_id=32,
                vanished_end_frame=39,
                candidate_frame=41,
                candidate_frame_raw=38,
                candidate_frame_before_refinement=40,
                x_um_before_refinement=47.0,
                y_um_before_refinement=110.0,
                z_um_before_refinement=320.0,
                x_um=44.0,
                y_um=90.0,
                z_um=230.0,
                score=0.82,
                base_score=0.93,
                candidate_id="test",
                review_rank=1,
                x_um_raw=40.0,
                y_um_raw=100.0,
                z_um_raw=715.0,
                _lineage_rank=0,
                _policy_score=0.81,
            )
        ]
    )
    return events, raw


def test_one_based_slice_calibration_and_saved_table_equal_one_pass():
    p, tracks = sample()
    original = p.copy()
    cfg = EventProjection(12300.0, 12000.0, blend_xy=True)
    first = p.assign(candidate_frame=40, x_um=47.0, y_um=110.0, z_um=320.0)
    motion = extended_event_features(first, tracks, tracks, UNITS, directional=True)
    q = cfg.from_tracks(p, tracks, UNITS)
    pd.testing.assert_frame_equal(cfg.from_motion(p, motion, UNITS), q, check_exact=True)
    assert q.z_um.item() == pytest.approx(950)
    assert q.x_um.item() == pytest.approx(47)
    assert q.y_um.item() == pytest.approx(95)
    assert q.projected_xy.item() and q.projected_z.item()
    for name in ("x_um", "y_um", "z_um"):
        assert q[name + "_before_projection"].equals(p[name])
    unchanged = p.columns.difference(["x_um", "y_um", "z_um"])
    pd.testing.assert_frame_equal(p[unchanged], q[unchanged], check_exact=True)
    pd.testing.assert_frame_equal(p, original, check_exact=True)
    assert cfg.audit(q)["z_supported"] == 1
    with pytest.raises(ValueError, match="already"):
        cfg.from_tracks(q, tracks, UNITS)
    with pytest.raises(ValueError, match="already"):
        align_event_depth(q, model_first_plane_um=12000, measurement_first_plane_um=12300)
    with pytest.raises(ValueError, match="before projecting"):
        rerank(q, None, None)


def test_projected_depth_does_not_require_blending_xy_and_aligns_only_once():
    p, tracks = sample()
    aligned = align_event_depth(p, model_first_plane_um=12000, measurement_first_plane_um=12300)
    q = EventProjection(12300, 12000).from_tracks(aligned, tracks, UNITS)
    assert q.z_um.item() == pytest.approx(950)
    assert q.z_um_before_projection.item() == 530 and q.model_z_um.item() == 230
    assert q.x_um.item() == 44 and q.y_um.item() == 90 and not q.projected_xy.item()
    with pytest.raises(ValueError, match="prior depth alignment"):
        EventProjection(9999, 12000).from_tracks(aligned, tracks, UNITS)


def test_do_not_use_one_sided_missing_or_disagreeing_projections():
    p, tracks = sample()
    cfg = EventProjection(12300, 12000, True)
    no_parent = tracks.loc[tracks.track_id.ne(15) | (tracks.frame == 39)]
    for raw in [
        no_parent,
        tracks.loc[tracks.frame.between(38, 42)],
        tracks.assign(z=np.where(tracks.frame < 40, 11, 40)),
    ]:
        q = cfg.from_tracks(p, raw, UNITS)
        assert not q.projected_z.item() and q.z_um.item() == 230
    assert q.projected_xy.item()  # Axial disagreement does not erase lateral agreement.
    empty = cfg.from_tracks(p.iloc[:0], tracks, UNITS)
    assert empty.empty and "projected_z" in empty
    with pytest.raises(ValueError, match="do not match"):
        cfg.from_tracks(p.assign(vanished_end_frame=38), tracks, UNITS)
    with pytest.raises(ValueError, match="do not match"):
        cfg.from_tracks(p.assign(candidate_frame_raw=29), tracks, UNITS)
    with pytest.raises(ValueError, match="one acquisition"):
        cfg.from_tracks(pd.concat([p, p.assign(synth_seed=2)]), tracks, UNITS)
    with pytest.raises(ValueError, match="finite"):
        EventProjection(float("nan"), 0)


def test_projection_cli_preserves_original_and_requires_both_plane_settings(tmp_path):
    events, tracks = sample()
    p = tmp_path / "p.parquet"
    t = tmp_path / "raw.parquet"
    output = tmp_path / "refined.parquet"
    events.to_parquet(p, index=False)
    tracks.to_parquet(t, index=False)
    argv = [
        "project-events",
        "--predictions",
        str(p),
        "--candidate-tracks",
        str(t),
        "--measurement-first-plane-um",
        "12300",
        "--event-origin-um",
        "12000",
        "--pixel-pitch-um",
        "5",
        "--slice-spacing-um",
        "65",
        "--output",
        str(output),
    ]
    assert main(argv) == 0 and main(argv) == 2
    assert pd.read_parquet(output).z_um.item() == pytest.approx(950)
    assert (
        main(
            [
                "infer-tracks",
                "--model",
                "unused",
                "--tracks",
                str(t),
                "--output",
                str(tmp_path / "run"),
                "--measurement-first-plane-um",
                "12300",
            ]
        )
        == 2
    )


def test_projection_requires_consistent_acquisition():
    from types import SimpleNamespace

    projection = EventProjection(74900, 74900)
    projection.check_acquisition(None)
    projection.check_acquisition(SimpleNamespace(reconstruction_start_um=74900))
    with pytest.raises(ValueError, match="first plane"):
        projection.check_acquisition(SimpleNamespace(reconstruction_start_um=64900))
