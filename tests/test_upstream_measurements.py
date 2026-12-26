"""HoloD3 hand-off contracts and a small optional test with the pinned Linker."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.io import read_table, write_json, write_table
from ra3d.tracks import read_tracks, read_linker_tracks
from ra3d.upstream import _link_measurements, _check_frames, detect, link


def particles():
    return pd.DataFrame(
        {
            "frame": [0, 2],
            "file": ["0001.png", "0003.png"],
            "row_id": [19, 12],
            "track_id": [20, 13],
            "conf": [0.9, 0.85],
            "xc": [80.0, 79.0],
            "yc": [60.0, 68.0],
            "seg_xc": [80.1, 79.1],
            "seg_yc": [60.3, 68.4],
            "w": [7.0, 7.0],
            "h": [8.0, 8.0],
            "slice": [6, 7],
            "slice_refined": [6.25, 7.75],
            "z_um": [262.5, 337.5],
            "depth_um": [20262.5, 20337.5],
            "diameter_px": [6.0, 6.0],
            "final_diameter_um": [24.0, 26.0],
            "rim_z_um": [265.0, 337.5],
            "rim_depth_um": [20265.0, 20337.5],
            "rim_diameter_um": [23.0, 26.0],
            "rim_applied": [True, False],
        }
    )


def write_run(directory):
    rows = particles()
    write_table(rows, directory / "particles_3d.csv")
    stats = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "file": ["0001.png", "0002.png", "0003.png"],
            "n_detections": [1, 0, 1],
        }
    )
    write_table(stats, directory / "frame_stats.csv")
    write_json(
        {
            "optics": {
                "pixel_pitch_um": 4.0,
                "slice_spacing_um": 50.0,
                "slice_count": 512,
                "reconstruction_start_um": 20000,
            },
            "selected_frames": 3,
        },
        directory / "pipeline_summary.json",
    )
    return rows


@pytest.mark.parametrize("mode", ["auto", "rim"])
def test_rim_physical_z_and_diameter_reach_both_linking_and_export(mode):
    rows = particles()
    rows.loc[0, "seg_xc"] = np.nan
    assert _link_measurements(rows, mode, 50) == "rim_z_um"
    np.testing.assert_allclose(rows.z_um, [265.0, 337.5])
    np.testing.assert_allclose(rows.depth_um, [20265.0, 20337.5])
    np.testing.assert_allclose(rows["slice"], [6.3, 7.75])
    np.testing.assert_allclose(rows.final_diameter_um, [23.0, 26.0])
    np.testing.assert_allclose(rows.seg_xc, [80.0, 79.1])


def test_original_refinements_and_paper_origin():
    original = particles()
    assert _link_measurements(original, "original", 50) == "slice_refined"
    np.testing.assert_allclose(original["slice"], [6.25, 7.75])
    np.testing.assert_allclose(original.final_diameter_um, [24.0, 26.0])
    paper = particles()
    paper["z_um"] = paper["slice"] * 50
    before = paper.copy()
    assert _link_measurements(paper, "paper", 50) == "slice"
    pd.testing.assert_frame_equal(paper, before)
    historical = paper.drop(columns=["slice_refined", "rim_z_um", "rim_diameter_um", "rim_depth_um"])
    assert _link_measurements(historical, "auto", 50) == "slice"
    np.testing.assert_allclose(historical["slice"], [6, 7])
    np.testing.assert_allclose(historical.z_um, [300.0, 350.0])


def test_malformed_corrections_cannot_silently_select_a_different_model():
    with pytest.raises(ValueError, match="rim_diameter_um"):
        _link_measurements(particles().drop(columns="rim_diameter_um"), "auto", 50)
    with pytest.raises(ValueError, match="nonfinite"):
        _link_measurements(particles().assign(rim_z_um=np.inf), "rim", 50)
    with pytest.raises(ValueError, match="positive"):
        _link_measurements(particles().assign(rim_diameter_um=0), "rim", 50)
    with pytest.raises(ValueError, match="exceeds"):
        _link_measurements(particles(), "rim", 50, slice_count=7)


def test_frame_ledger_accepts_empty_frames_but_rejects_lost_or_misaligned_rows(tmp_path):
    rows = write_run(tmp_path)
    stats = tmp_path / "frame_stats.csv"
    assert _check_frames(rows, stats, 3) == 1
    for incorrect in [rows.iloc[:1], rows.assign(file="other.png")]:
        with pytest.raises(ValueError, match="frame_stats"):
            _check_frames(incorrect, stats, 3)


@pytest.mark.parametrize(
    "values,fast",
    [
        ([1e-4, -12.75, 0.0, 1023.1234567891011], True),
        ([2.0713476639223932e-5, 0.3125], False),
        ([7561871873283677.0, 1.75], False),
        ([-0.0, 9.5], False),
        ([1.0, 249.0], False),
        ([np.nan, 0.625], False),
    ],
)
def test_compact_csv_preserves_linker_parsing_and_raw_coordinates(tmp_path, values, fast):
    from ra3d._compact_link import _plain_decimals, _write_association_input

    frame = pd.DataFrame(
        {
            "frame": np.arange(len(values)),
            "row_id": np.arange(len(values))[::-1],
            "file": 'frame, "近".png',
            "slice": 12.375,
            "z_lap": values,
            "_sensor_seg_xc": values,
        }
    )
    assert _plain_decimals(frame) is fast
    frame.to_csv(tmp_path / "expected.csv", index=False)
    _write_association_input(
        frame.assign(z_um=20.0, rim_depth_um=21000.0, final_diameter_um=85.0), tmp_path / "actual.csv"
    )
    expected = pd.read_csv(tmp_path / "expected.csv")
    actual = pd.read_csv(tmp_path / "actual.csv")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    np.testing.assert_array_equal(np.signbit(actual.z_lap), np.signbit(expected.z_lap))


def test_association_uses_one_unit_for_flow_boxes_distances_and_sizes():
    from ra3d._compact_link import _scale_for_association

    source = particles().assign(z_lap=-1.0, x_lap=50.0, y_lap=100.0)
    data = source.copy()
    _scale_for_association(data, 10)
    pd.testing.assert_frame_equal(data, source)
    _scale_for_association(data, 6.5)
    for col in ("xc", "yc", "seg_xc", "seg_yc", "x_lap", "y_lap", "diameter_px", "w", "h"):
        np.testing.assert_allclose(data[col], source[col] * 0.65)
    np.testing.assert_array_equal(data.z_lap, source.z_um / 10)
    np.testing.assert_array_equal(data._sensor_diameter_px, source.diameter_px)
    for col in ("slice", "z_um", "frame", "row_id", "conf", "final_diameter_um"):
        np.testing.assert_array_equal(data[col], source[col])
    with pytest.raises(ValueError, match="z_um"):
        _scale_for_association(source.drop(columns="z_um"), 6.5)


def test_calibrated_association_does_not_change_paper_or_full_output(tmp_path):
    with pytest.raises(ValueError, match="--compact"):
        link(tmp_path, tmp_path / "full", physical_gates=True)
    with pytest.raises(ValueError, match="paper"):
        link(tmp_path, tmp_path / "paper", estimates="paper", physical_gates=True, compact=True)


@pytest.mark.integration
def test_real_association_requires_calibration(tmp_path):
    pytest.importorskip("holod3_linker")
    for settings in ({}, {"pixel_pitch_um": 4}, {"slice_spacing_um": 100}):
        with pytest.raises(ValueError, match="pixel pitch and slice spacing"):
            link(tmp_path, tmp_path / "bad", compact=True, physical_gates=True, **settings)


@pytest.mark.integration
@pytest.mark.parametrize("segmented", [False, True])
def test_association_keeps_the_sensor_table_and_same_links_at_another_pitch(tmp_path, segmented):
    pytest.importorskip("holod3_linker")
    from ra3d.physical_tracks import normalize_file
    from ra3d.tracks import read_link_record

    ref = particles()
    ref["frame"] = [0, 1]
    ref["xc"] = [80.0, 96.0]
    ref["seg_xc"] = [80.125, 96.125]
    if not segmented:
        ref = ref.drop(columns=["seg_xc", "seg_yc"])
    baseline = None
    for pitch in (10, 5, 20):
        directory = tmp_path / str(pitch)
        scaled = ref.copy()
        for key in ("xc", "yc", "w", "h", "seg_xc", "seg_yc", "diameter_px"):
            if key in scaled:
                scaled[key] *= 10 / pitch
        source = write_table(scaled, directory / "particles_3d.csv")
        write_json(
            {"optics": {"pixel_pitch_um": pitch, "slice_spacing_um": 50, "reconstruction_start_um": 20000}},
            directory / "pipeline_summary.json",
        )
        linked = directory / "linked"
        run(
            parser().parse_args(
                ["link", "--compact", "--physical-gates", "--particles", str(source), "--output", str(linked)]
            )
        )
        receipt = json.loads((linked / "ra3d_link.json").read_text())
        assert receipt["pixel_pitch_um"] == pitch and receipt["association_unit_um"] == 10
        assert receipt["tracks"] == 1
        assert (
            json.loads((linked / "compact_link_summary.json").read_text())["parameters"][
                "association_unit_um"
            ]
            == 10
        )
        sensor = read_tracks(linked / "trajectory3d.parquet").sort_values("frame")
        for axis in "xy":
            key = ("seg_" if segmented else "") + axis + "c"
            np.testing.assert_allclose(sensor[axis], scaled[key])
        np.testing.assert_allclose(sensor.diameter_px, scaled.rim_diameter_um / pitch)
        np.testing.assert_allclose(sensor.z, [6.3, 7.75])
        normal = directory / "normalized"
        normalize_file(normal, link_run=linked, fps=4000, field_width_um=10240, event_origin_um=20000)
        path, _, info = read_link_record(normal)
        assert info["association_unit_um"] == 10
        table = read_tracks(path)
        if baseline is None:
            baseline = table
        pd.testing.assert_frame_equal(table, baseline)
        malformed = json.loads((normal / "ra3d_link.json").read_text())
        malformed["normalization"]["association_unit_um"] = 8
        write_json(malformed, normal / "ra3d_link.json")
        with pytest.raises(ValueError, match="association_unit_um"):
            read_link_record(normal)
        if pitch == 5:
            # In native pixels the same displacement exceeds the startup gate.
            original = directory / "original"
            link(source, original, compact=True)
            assert read_tracks(original / "trajectory3d.parquet").track_id.nunique() == 2
            write_json({**receipt, "association_unit_um": 8}, linked / "ra3d_link.json")
            with pytest.raises(ValueError, match="association_unit_um"):
                read_link_record(linked)
        pd.testing.assert_frame_equal(read_table(source), scaled)


def test_aggregate_import_matches_compact_fallback_centres(tmp_path):
    path = tmp_path / "tracks.csv"
    rows = particles().drop(columns=["seg_xc", "seg_yc"])
    rows["x_lap"] = np.array([113.0011, 114.0001], dtype=np.float32)
    rows["y_lap"] = np.array([90.002, 91.0002], dtype=np.float32)
    write_table(rows, path)
    imported = read_linker_tracks(path)
    expected = rows.sort_values("track_id")
    np.testing.assert_array_equal(imported.x, expected.x_lap.astype(float))
    np.testing.assert_array_equal(imported.y, expected.y_lap.astype(float))
    assert imported.z.dtype == np.float64


@pytest.mark.parametrize("choice", ["auto", "phase-overlap", "no-phase-overlap", "phase-overlap-scaled"])
def test_detect_uses_selected_venv_and_holod3_policy(tmp_path, monkeypatch, choice):
    root = tmp_path / "checkout"
    (root / "holod3").mkdir(parents=True)
    (root / "holod3/cli.py").touch()
    python = root / "python"
    python.symlink_to(sys.executable)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    args = [
        "detect",
        "--holod3-root",
        str(root),
        "--holod3-python",
        str(python),
        "--acquisition",
        "input.yaml",
        "--output",
        "detected",
        "--device",
        "cuda:1",
        "--plan",
    ]
    if choice != "auto":
        args.append("--" + choice)
    if choice == "phase-overlap":
        args.extend(["--detector", "center", "--detector-weights", "center.pt"])
    run(parser().parse_args(args))
    command, opts = calls[0]
    assert command[0] == str(python)
    assert opts["cwd"] == root and opts["check"] is True
    assert "--dry-run" in command
    assert command[command.index("--acquisition") + 1] == str(Path("input.yaml").resolve())
    if choice == "phase-overlap":
        assert "--phase-overlap" in command and "--preset" not in command
        assert command[command.index("--detector-weights") + 1] == str(Path("center.pt").resolve())
        assert command[command.index("--yolo-device") + 1] == "cuda:1"
    elif choice == "phase-overlap-scaled":
        assert command[command.index("--preset") + 1] == "phase-overlap-scaled"
        assert "--phase-overlap" not in command and "--depth-backend" not in command
        with pytest.raises(SystemExit):
            parser().parse_args([*args, "--no-phase-overlap"])
    elif choice == "no-phase-overlap":
        assert command[command.index("--preset") + 1] == "portable-torch"
        assert "--detector" not in command
    else:
        assert "--preset" not in command and "--phase-overlap" not in command
        assert command[command.index("--depth-backend") + 1] == "torch"
        assert command[command.index("--yolo-device") + 1] == "1"


def test_strict_phase_rejects_mixed_model_files(tmp_path):
    (tmp_path / "holod3").mkdir()
    (tmp_path / "holod3/cli.py").touch()
    with pytest.raises(ValueError, match="depth and diameter"):
        detect("input", "output", holod3_root=tmp_path, phase_overlap=True, weights={"diameter": "old.pt"})
    with pytest.raises(ValueError, match="depth and diameter"):
        detect(
            "input",
            "output",
            holod3_root=tmp_path,
            phase_overlap_scaled=True,
            weights={"depth-primary": "old.pt"},
        )
    with pytest.raises(ValueError, match="one phase-overlap"):
        detect("input", "output", holod3_root=tmp_path, phase_overlap_scaled=True, phase_overlap=False)


@pytest.mark.integration
@pytest.mark.parametrize("size,height", [(1024, 4096), ([1024, 768], 3072)])
def test_real_linker_carries_sensor_geometry_into_normalization(tmp_path, size, height):
    pytest.importorskip("holod3_linker")
    from ra3d.physical_tracks import normalize_file
    from ra3d.tracks import read_link_record

    source = tmp_path / "particles"
    write_run(source)
    path = source / "pipeline_summary.json"
    settings = json.loads(path.read_text())
    settings["optics"].update(image_size_px=size, wavelength_um=0.532)
    write_json(settings, path)
    raw = tmp_path / "linked"
    link(source, raw, estimates="rim", compact=True)
    normalized = tmp_path / "metric"
    normalize_file(normalized, link_run=raw, fps=2000, event_origin_um=20100)
    table, units, info = read_link_record(normalized)
    assert info["measurement_grid"] == dict(image_size_px=size, wavelength_um=0.532, slice_count=512)
    assert (info["field_width_um"], info["field_height_um"]) == (4096, height)
    assert (info["depth_min_um"], info["depth_max_um"]) == (-100, 25450)
    assert units == dict(pixel_pitch_um=10, slice_spacing_um=100, measurement_first_plane_um=20100)
    data = read_tracks(table).sort_values("frame")
    np.testing.assert_allclose((data.z - 1) * 100, [165, 237.5])
    np.testing.assert_allclose(data.diameter_px * 10, [23, 26])
    with pytest.raises(ValueError, match="field-width-um conflicts"):
        normalize_file(tmp_path / "bad", link_run=raw, fps=2000, event_origin_um=20100, field_width_um=500)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["rim", "paper"])
def test_real_linker_retains_ids_gaps_and_subslice_coordinates(tmp_path, mode):
    pytest.importorskip("holod3_linker")
    directory = tmp_path / "measurements"
    original = write_run(directory)
    output = tmp_path / "linked"
    result = link(directory, output, estimates=mode, frame_offset=10)
    assert result.summary()["parameters"]["depth_repair"] == ("off" if mode == "paper" else "split")
    audit = json.loads((output / "ra3d_link.json").read_text())
    assert audit["pixel_pitch_um"] == 4.0
    assert audit["slice_spacing_um"] == 50.0
    assert audit["measurement_first_plane_um"] == 20000
    assert audit["empty_frames_in_ledger"] == 1
    linked = read_table(result.tracks_csv).sort_values("frame")
    assert linked.row_id.tolist() == [19, 12]
    assert linked.frame.tolist() == [10, 12]
    np.testing.assert_allclose(linked.z_lap, (original.rim_z_um if mode == "rim" else original.z_um) / 4)
    np.testing.assert_allclose(
        linked.diameter_px, (original.rim_diameter_um if mode == "rim" else original.final_diameter_um) / 4
    )
    table = read_tracks(output / "trajectory3d.parquet")
    pd.testing.assert_frame_equal(table, read_tracks(result.trajectory_dir), check_exact=True)
    np.testing.assert_allclose(table.sort_values("frame").z, [6.3, 7.75] if mode == "rim" else [6.0, 7.0])
    pd.testing.assert_frame_equal(read_table(directory / "particles_3d.csv"), original)


@pytest.mark.integration
@pytest.mark.parametrize("mode,repair", [("rim", "split"), ("original", "audit"), ("paper", "off")])
def test_compact_link_matches_full_trajectories_and_provenance(tmp_path, mode, repair):
    pytest.importorskip("holod3_linker")
    directory = tmp_path / "measurements"
    original = write_run(directory)
    if mode == "original":
        # Force the same float32 box-center fallback as in the full exporter.
        original = original.drop(columns=["seg_xc", "seg_yc", "row_id"])
        original.loc[0, "xc"] = 80.123456789
        write_table(original, directory / "particles_3d.csv")
    compact = tmp_path / "compact"
    command = [
        "link",
        "--particles",
        str(directory),
        "--output",
        str(compact),
        "--estimates",
        mode,
        "--depth-repair",
        repair,
        "--frame-offset",
        "10",
        "--compact",
    ]
    supplied = run(parser().parse_args(command))
    assert supplied == {
        "parquet": str(compact / "trajectory3d.parquet"),
        "row_map": str(compact / "row_map.parquet"),
    }
    full = tmp_path / "full"
    result = link(directory, full, estimates=mode, depth_repair=repair, frame_offset=10)
    assert not (compact / "trajectory3d").exists()
    assert not list(compact.glob("tracks_with*.csv"))
    for path in ("trajectory3d.parquet", "tracks_summary.csv"):
        assert (full / path).read_bytes() == (compact / path).read_bytes()
    if repair != "off":
        assert (full / "depth_link_cuts.csv").read_bytes() == (compact / "depth_link_cuts.csv").read_bytes()
    columns = ["frame", "row_id", "track_id"]
    if repair == "split":
        columns.append("linker_parent_track_id")
    pd.testing.assert_frame_equal(read_table(supplied["row_map"]), read_table(result.tracks_csv)[columns])
    audit = json.loads((compact / "ra3d_link.json").read_text())
    assert audit["measurement_first_plane_um"] == 20000
    assert audit.pop("compact") and len(audit.pop("row_map_sha256")) == 64
    assert audit == json.loads((full / "ra3d_link.json").read_text())
    summary = json.loads((compact / "compact_link_summary.json").read_text())
    assert summary["counts"] == result.summary()["counts"]
    assert summary["parameters"] == result.summary()["parameters"]
    with pytest.raises(FileExistsError, match="empty directory"):
        run(parser().parse_args(command))
    pd.testing.assert_frame_equal(read_table(directory / "particles_3d.csv"), original)
