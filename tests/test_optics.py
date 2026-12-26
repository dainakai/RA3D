"""Optical grid checks need no image files or upstream installation."""

import json
from pathlib import Path

import pytest
import yaml

from ra3d.cli import main
from ra3d.io import sha256, write_json
from ra3d.optics import inspect_optics


def acquisition(folder, *, mode="dual_phase_retrieval", stride=2, supplied=False, **values):
    data = {
        "schema_version": 1,
        "name": "example",
        "description": "No image paths should be accessed.",
        "mode": mode,
        "frames": {"primary_holograms": "missing"},
        "optics": dict(
            wavelength_um=0.532,
            pixel_pitch_um=6.5,
            image_size_px=[768, 640],
            reconstruction_start_um=40300,
            slice_spacing_um=60,
            slice_count=512,
        ),
        "reconstruction": dict(minip_slice_step=stride),
    }
    if mode == "dual_phase_retrieval":
        data["frames"]["secondary_holograms"] = "not-created"
        data["optics"]["phase_retrieval_distance_um"] = 16500
    if supplied:
        data["frames"]["minip"] = "supplied"
    data["optics"].update(values)
    path = folder / "camera.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_track_install_can_add_yaml_without_image_dependencies(monkeypatch, capsys):
    import sys

    source = Path(__file__).parents[1] / "examples" / "holod3-acquisition.yaml"
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert main(["inspect-optics", "--acquisition", str(source), "--event-origin-um", "74900"]) == 2
    message = capsys.readouterr().err
    assert "python -m pip install 'PyYAML>=6'" in message
    assert "deployment.json" not in message


def test_inspect_before_measurement_and_require_coverage(tmp_path, capsys):
    source = Path(__file__).parents[1] / "examples" / "holod3-acquisition.yaml"
    f = tmp_path / "geometry.json"
    opts = [
        "inspect-optics",
        "--acquisition",
        str(source),
        "--event-origin-um",
        "74900",
        "--depth-min-um",
        "0",
        "--depth-max-um",
        "102300",
        "--output",
        str(f),
    ]
    assert main([*opts, "--require-coverage"]) == 2
    assert "100 after" in capsys.readouterr().err
    assert not f.exists()
    assert main(opts) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(f.read_text())
    assert result["acquisition_sha256"] == sha256(source)
    assert result["depth_min_um"] == -10000
    assert result["depth_max_um"] == 92300
    assert result["generated_projection"] == dict(
        minip_slice_step=2, planes=512, spacing_um=200, last_relative_um=92200
    )
    assert result["requested_interval"] == dict(
        depth_min_um=0,
        depth_max_um=102300,
        covered=False,
        shared_span_um=92300,
        missing_near_um=0,
        missing_far_um=10000,
        extra_planes_near=0,
        extra_planes_far=100,
        extended_start_um=64900,
        extended_end_um=177200,
        extended_slice_count=1124,
    )
    assert main(opts) == 2
    assert "new JSON" in capsys.readouterr().err


def test_lateral_extent_phase_spacing_and_projection_stride(tmp_path):
    source = acquisition(tmp_path)
    r = inspect_optics(
        source, event_origin_um=40000, depth_min_um=300, depth_max_um=30960, require_coverage=True
    )
    assert r["requested_interval"]["covered"] is True
    assert (r["field_width_um"], r["field_height_um"], r["last_plane_um"]) == (4992, 4160, 70960)
    assert r["scaled_model_spacing_um"] == pytest.approx(100 * 0.65**2 * 0.6328 / 0.532)
    assert r["generated_projection"]["last_relative_um"] == 30900
    assert r["checked_run"] is None
    assert "not-created" not in str(r)
    source = acquisition(tmp_path, mode="single_gabor", supplied=True)
    single = inspect_optics(source, event_origin_um=0)
    assert single["generated_projection"] is single["phase_retrieval_distance_um"] is None
    assert single["requested_interval"] is None


@pytest.mark.parametrize(
    "bounds,expected",
    [
        ((0.0, 0.9), (0.3, 0.3, 0.3, 3, 3)),
        ((0.0, 0.1), (0.1, 0, 0.0, 3, 0)),
        ((1.0, 1.25), (0.0, 0.25, 0.0, 0, 7)),
        ((0.2, 0.65), (0.1, 0.05, 0.3, 1, 1)),
        ((0.3, 0.6), (0.0, 0.0, 0.3, 0, 0)),
    ],
)
def test_decimal_planes_and_disjoint_intervals(tmp_path, bounds, expected):
    source = acquisition(tmp_path, reconstruction_start_um=40000.3, slice_count=4, slice_spacing_um=0.1)
    report = inspect_optics(source, event_origin_um=40000, depth_min_um=bounds[0], depth_max_um=bounds[1])
    t = report["requested_interval"]
    assert (
        tuple(
            t[k]
            for k in (
                "missing_near_um",
                "missing_far_um",
                "shared_span_um",
                "extra_planes_near",
                "extra_planes_far",
            )
        )
        == expected
    )
    assert t["extended_start_um"] <= 40000 + bounds[0]
    assert t["extended_end_um"] >= 40000 + bounds[1]
    assert t["extended_slice_count"] == 4 + sum(expected[3:])


def test_verified_acquisition_and_summary_are_independent_of_paths(tmp_path):
    source = acquisition(tmp_path, image_size_px=1024)
    data = yaml.safe_load(source.read_bytes())
    base = inspect_optics(source, event_origin_um=40300)
    summary = dict(
        holography_mode=data["mode"],
        acquisition_config_sha256=sha256(source),
        optics=base["optics"],
        phase_scaling=dict(model_spacing_um=base["scaled_model_spacing_um"], depth_span_um=30660),
    )
    path = write_json(summary, tmp_path / "pipeline_summary.json")
    opts = dict(particles=tmp_path, event_origin_um=40300)
    report = inspect_optics(source, **opts)
    assert report["checked_run"] == dict(pipeline_summary_sha256=sha256(path), phase_scaling_recorded=True)
    summary["phase_scaling"]["model_spacing_um"] = 60
    write_json(summary, path)
    with pytest.raises(ValueError, match="phase_scaling.model_spacing_um"):
        inspect_optics(source, **opts)
    summary["phase_scaling"] = None
    write_json(summary, path)
    assert not inspect_optics(source, **opts)["checked_run"]["phase_scaling_recorded"]
    summary["optics"]["wavelength_um"] = 0.6328
    write_json(summary, path)
    with pytest.raises(ValueError, match="disagree"):
        inspect_optics(source, **opts)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        inspect_optics(source, **opts)


@pytest.mark.parametrize(
    "key,value",
    [
        ("pixel_pitch_um", False),
        ("wavelength_um", 0),
        ("wavelength_um", float("inf")),
        ("slice_count", 1),
        ("slice_count", 2.5),
        ("image_size_px", [768, -1]),
        ("slice_spacing_um", 0),
        ("phase_retrieval_distance_um", None),
        ("reconstruction_start_um", "123"),
        ("wavelength_um", 1e-320),
    ],
)
def test_invalid_grid(tmp_path, key, value):
    with pytest.raises(ValueError):
        inspect_optics(acquisition(tmp_path, **{key: value}), event_origin_um=0)


def test_reject_ambiguous_input_and_missing_target(tmp_path):
    path = acquisition(tmp_path)
    for kw in [dict(require_coverage=True), dict(depth_min_um=1), dict(depth_min_um=2, depth_max_um=2)]:
        with pytest.raises(ValueError, match="--depth-"):
            inspect_optics(path, event_origin_um=0, **kw)
    path.write_text(path.read_text() + "name: duplicate\n")
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_optics(path, event_origin_um=0)
    for name in ["description", "frames", "name"]:
        path = acquisition(tmp_path)
        data = yaml.safe_load(path.read_bytes())
        del data[name]
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError, match=name):
            inspect_optics(path, event_origin_um=0)
