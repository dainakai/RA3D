"""Track-only inference must not depend on how the same observations were sampled."""

import json

import numpy as np
import pandas as pd
import pytest

from ra3d.cli import parser, run
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration, EventProjection
from ra3d.features import generate_candidates
from ra3d.io import read_table, sha256, write_json, write_table
from ra3d.physical_tracks import DetectorUnits, normalize_file, normalize_tracks
from ra3d.tracks import read_detector_input, read_link_record, write_review_tracks
from ra3d.triplets import triplet_features


def physical():
    return pd.DataFrame(
        {
            "track_id": [9, 1, 5],
            "frame": [11, 10, 10],
            "x_um": [890.0, 800.0, 920.0],
            "y_um": [840.0] * 3,
            "z_um": [75300.0] * 3,
            "diameter_um": [np.cbrt(100**3 + 140**3), 100, 140],
            "vx_um_frame": [50.0, 80, -40],
            "vy_um_frame": [30.0] * 3,
            "vz_um_frame": [-150.0] * 3,
        }
    )


def indexed(pitch, step, first):
    t = physical()
    return t[["track_id", "frame"]].assign(
        x=t.x_um / pitch,
        y=t.y_um / pitch,
        z=1 + (t.z_um - first) / step,
        diameter_px=t.diameter_um / pitch,
        vx=t.vx_um_frame / pitch,
        vy=t.vy_um_frame / pitch,
        vz=t.vz_um_frame / step,
    )


@pytest.mark.parametrize(
    "pitch,step,first", [(10, 100, 74900), (5, 50, 64900), (6.4, 125, 52500), (14.3, 72.4, 80800)]
)
def test_equivalent_coordinates(pitch, step, first):
    obs = physical().assign(scene_id=42, postOutProb=0.05, ignore_this="private")
    original = obs.copy()
    result = normalize_tracks(obs, event_origin_um=74900)
    pd.testing.assert_frame_equal(obs, original, check_exact=True)
    assert "ignore_this" not in result and result.scene_id.eq(42).all() and result.postOutProb.eq(0.05).all()
    obs = indexed(pitch, step, first)
    before = obs.copy()
    converted = normalize_tracks(
        obs,
        event_origin_um=74900,
        pixel_pitch_um=pitch,
        slice_spacing_um=step,
        measurement_first_plane_um=first,
    )
    pd.testing.assert_frame_equal(obs, before, check_exact=True)
    pd.testing.assert_frame_equal(result[converted.columns], converted, atol=1e-12, rtol=0)
    assert list(result.track_id) == [1, 5, 9]
    assert list(result.vx) == [8, -4, 5] and result.vz.eq(-1.5).all()
    units = DetectorUnits(image_size_px=110.75, field_height_um=845.25)
    events, features = triplet_features(converted, DepthCalibration(74900, 74900), units)
    assert len(events) == 1 and features.edge[0] == pytest.approx(5.25)
    np.testing.assert_allclose(events.loc[0, ["x_um", "y_um", "z_um"]], [890, 840, 400], atol=1e-10)


def test_reference_preserves_every_bit_and_relative_depth_can_be_negative():
    t = indexed(10, 100, 74900)
    t["z"] = [1e-12, 12.345678910321, 0.949]
    result = normalize_tracks(
        t, event_origin_um=74900, pixel_pitch_um=10, slice_spacing_um=100, measurement_first_plane_um=74900
    )
    pd.testing.assert_frame_equal(result, t.sort_values("track_id").reset_index(drop=True), check_exact=True)
    obs = physical().assign(z_um=-120)
    assert normalize_tracks(obs, event_origin_um=0).z.eq(1 - 120 / 100).all()


@pytest.mark.parametrize("pitch,step,first", [(10, 100, 74900), (12.8, 200, 52900), (6.5, 60, 40300)])
def test_indexed_via_micrometres_matches_float64_physical_export(tmp_path, pitch, step, first):
    rng = np.random.default_rng(205)
    values = rng.uniform(size=(7, 60))
    t = pd.DataFrame(dict(zip(("x", "y", "z", "diameter_px", "vx", "vy", "vz"), values)))
    t = t.assign(track_id=np.arange(len(t)) // 3, frame=np.arange(len(t)) % 3, postOutProb=0.1)
    t.loc[0, "z"] = 1e-12
    t["vz"] -= 0.5
    origin = 74900
    metric = t[["track_id", "frame", "postOutProb"]].assign(
        x_um=t.x * pitch,
        y_um=t.y * pitch,
        z_um=(t.z - 1) * step + (first - origin),
        diameter_um=t.diameter_px * pitch,
        vx_um_frame=t.vx * pitch,
        vy_um_frame=t.vy * pitch,
        vz_um_frame=t.vz * step,
    )
    sensor = write_table(t, tmp_path / "sensor.parquet")
    exported = write_table(metric, tmp_path / "metric.parquet")
    common = dict(fps=4000, field_width_um=10240)
    options = dict(
        tracks=sensor,
        event_origin_um=origin,
        pixel_pitch_um=pitch,
        slice_spacing_um=step,
        measurement_first_plane_um=first,
        **common,
    )
    old = normalize_file(tmp_path / "old", **options)
    via = normalize_file(tmp_path / "via", via_micrometres=True, **options)
    physical_run = normalize_file(tmp_path / "metric", event_origin_um=0, physical_tracks=exported, **common)
    assert via["trajectory_sha256"] == physical_run["trajectory_sha256"]
    assert via["trajectory_sha256"] != old["trajectory_sha256"]
    _, geometry, info = read_link_record(tmp_path / "via")
    assert geometry["measurement_first_plane_um"] == origin
    assert info == {**old["normalization"], "via_micrometres": True}
    for bad in (False, 1, "true"):
        via["normalization"]["via_micrometres"] = bad
        write_json(via, tmp_path / "via" / "ra3d_link.json")
        with pytest.raises(ValueError, match="via_micrometres"):
            read_link_record(tmp_path / "via")


def test_via_micrometres_requires_indices_and_normalization(tmp_path):
    with pytest.raises(ValueError, match="via-micrometres"):
        normalize_tracks(physical(), event_origin_um=0, via_micrometres=True)
    for source in (["--link-run", "raw"], ["--physical-tracks", "raw.csv", "--normalize"]):
        with pytest.raises(ValueError, match="via-micrometres"):
            cli(
                "infer-combined",
                "--models",
                "models",
                *source,
                "--via-micrometres",
                "--event-origin-um",
                0,
                "--output",
                tmp_path / "unused",
            )
    assert not (tmp_path / "unused").exists()


def test_reconstruction_limits_and_rectangular_edges_are_independent():
    table = pd.DataFrame(
        [(i, f, 45 + i, 40.0, 800.0, 8.0) for i, n in [(0, 10), (1, 32)] for f in range(n)],
        columns=["track_id", "frame", "x", "y", "z", "diameter_px"],
    )

    def penalty(**kw):
        units = DetectorUnits(image_size_px=100, field_height_um=kw.pop("height", 1000), **kw)
        result = generate_candidates(table, units)
        assert len(result) > 0 and result.boundary_exit_score.nunique() == 1
        return result.boundary_exit_score[0]

    assert penalty() == 0
    assert penalty(height=420) == pytest.approx(0.6)
    assert penalty(depth_min_um=0, depth_max_um=80000) == pytest.approx(0.6)
    assert penalty(depth_min_um=79850, depth_max_um=90000) == pytest.approx(0.8)
    assert penalty(depth_min_um=0, depth_max_um=90000) == 0
    assert penalty(depth_min_um=0, depth_max_um=10000) == 1
    assert generate_candidates(table, Units(image_size_px=100)).boundary_exit_score.eq(1).all()


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(diameter_um=0), "positive"),
        (dict(x_um=True), "numeric"),
        (dict(track_id=[-1, 1, 5]), "nonnegative"),
        (dict(track_id=2**63), "64-bit"),
        (dict(frame=2.5), "integers"),
        (dict(vy_um_frame=np.inf), "nonfinite"),
        (dict(x=0), "Ambiguous"),
        (dict(slice=0), "Ambiguous"),
        (dict(vx=0), "Ambiguous"),
        (dict(scene_id=[1, 1, 2]), "one recording"),
        (dict(track_id=1), "duplicate"),
    ],
)
def test_invalid_data(changes, reason):
    with pytest.raises(ValueError, match=reason):
        normalize_tracks(physical().assign(**changes), event_origin_um=0)


def cli(*args):
    return run(parser().parse_args(list(map(str, args))))


def make_run(folder):
    source = write_table(physical(), folder / "external.csv")
    target = folder / "normalized"
    meta = cli(
        "normalize-tracks",
        "--physical-tracks",
        source,
        "--field-width-um",
        1302.5,
        "--field-height-um",
        940,
        "--fps",
        1536,
        "--event-origin-um",
        74900,
        "--depth-min-um",
        -870,
        "--depth-max-um",
        9000,
        "--output",
        target,
    )
    assert meta["normalization"]["source_sha256"] == sha256(source)
    assert meta["observations"] == 3 and meta["tracks"] == 3
    return target


@pytest.mark.parametrize("command", ["infer-combined", "infer-triplets", "infer-tracks"])
def test_cli_supplies_physical_field_to_all_models(tmp_path, monkeypatch, command):
    root = make_run(tmp_path).rename(tmp_path / "moved")
    raw = root / "trajectory3d.parquet"
    meta = json.loads((root / "ra3d_link.json").read_text())
    assert meta["trajectory_sha256"] == sha256(raw)
    assert read_table(raw).z.eq(5).all()
    fn, options = {
        "infer-combined": ("combined.infer_combined", ["--models", "kit"]),
        "infer-triplets": ("triplet_model.infer_triplets", ["--model", "kit"]),
        "infer-tracks": ("track_model.infer_tracks", ["--model", "kit", "--tracks", "smooth", "--blend-xy"]),
    }[command]
    monkeypatch.setattr("ra3d." + fn, lambda tracks, *args, **kw: (tracks, kw))
    args = [command, "--link-run", root, "--output", "events", *options, "--event-origin-um", 74900]
    path, info = cli(*args)
    assert info["units"] == DetectorUnits(
        image_size_px=130.25, field_height_um=940, fps=1536, depth_min_um=-870, depth_max_um=9000
    )
    assert info["normalization"] == meta["normalization"]
    if command == "infer-tracks":
        assert path == "smooth" and info["candidate_tracks"] == raw
        assert info["projection"] == EventProjection(74900, 74900, True)
    else:
        assert path == raw and info["calibration"] == DepthCalibration(74900, 74900)
    for option in ("--event-origin-um", "--fps", "--image-size-px", "--pixel-pitch-um", "--slice-spacing-um"):
        with pytest.raises(ValueError, match=option + " conflicts"):
            cli(*args, option, 42)


def test_cli_linked_input_checked_and_applied_once(tmp_path):
    link = tmp_path / "link"
    raw = write_table(indexed(8, 125, 52500), link / "trajectory3d.parquet")
    write_json(
        dict(
            trajectory_sha256=sha256(raw),
            pixel_pitch_um=8,
            slice_spacing_um=125,
            measurement_first_plane_um=52500,
        ),
        link / "ra3d_link.json",
    )
    dest = tmp_path / "output"
    opts = dict(field_width_um=1234.5, event_origin_um=74900, fps=4000)
    with pytest.raises(ValueError, match="conflicts"):
        normalize_file(dest, link_run=link, slice_spacing_um=50, **opts)
    result = normalize_file(dest, link_run=link, **opts)
    path, geometry, record = read_link_record(dest)
    assert geometry == dict(pixel_pitch_um=10, slice_spacing_um=100, measurement_first_plane_um=74900)
    assert result["normalization"] == record and record["measurement_first_plane_um"] == 52500
    assert record["field_height_um"] == 1234.5
    pd.testing.assert_frame_equal(normalize_tracks(physical(), event_origin_um=74900), read_table(path))
    with pytest.raises(FileExistsError, match="empty"):
        normalize_file(dest, link_run=link, **opts)
    for source in (dict(link_run=dest), dict(tracks=path)):
        with pytest.raises(ValueError, match="Already normalized"):
            normalize_file(tmp_path / "double", **source, **opts)
    with pytest.raises(ValueError, match="require"):
        normalize_file(tmp_path / "missing", tracks=raw, **opts)


@pytest.mark.parametrize(
    "command,model,entry",
    [
        ("infer-combined", "--models", "ra3d.combined.infer_combined"),
        ("infer-triplets", "--model", "ra3d.triplet_model.infer_triplets"),
    ],
)
@pytest.mark.parametrize("source", ["physical", "indexed", "linked", "linked-via", "indexed-via"])
def test_inline_normalization_matches_saved_input(tmp_path, monkeypatch, command, model, entry, source):
    directory = tmp_path / "raw"
    raw = write_table(indexed(8, 125, 52500), directory / "trajectory3d.parquet")
    write_json(
        dict(
            trajectory_sha256=sha256(raw),
            pixel_pitch_um=8,
            slice_spacing_um=125,
            measurement_first_plane_um=52500,
            measurement_grid=dict(image_size_px=[1280, 960], wavelength_um=0.532, slice_count=1024),
            association_unit_um=10,
        ),
        directory / "ra3d_link.json",
    )
    external = write_table(physical(), tmp_path / "positions.csv")
    field = [
        "--field-width-um",
        "10240",
        "--field-height-um",
        "7680",
        "--depth-min-um",
        "-22400",
        "--depth-max-um",
        "105475",
    ]
    inputs = {
        "physical": ["--physical-tracks", str(external), *field],
        "indexed": [
            "--tracks",
            str(raw),
            "--measurement-first-plane-um",
            "52500",
            "--pixel-pitch-um",
            "8",
            "--slice-spacing-um",
            "125",
            *field,
        ],
        "linked": ["--link-run", str(directory)],
    }[source.removesuffix("-via")]
    if source.endswith("-via"):
        inputs.append("--via-micrometres")
    shared = ["--event-origin-um", "74900", "--fps", "2500"]
    staged = cli("normalize-tracks", *inputs, *shared, "--output", tmp_path / "normalized")
    assert staged["normalization"].get("via_micrometres", False) is source.endswith("-via")

    def capture(recording, *args, **kwargs):
        assert kwargs["normalization"] == staged["normalization"]
        assert kwargs["units"] == DetectorUnits(
            image_size_px=1024, field_height_um=7680, depth_min_um=-22400, depth_max_um=105475, fps=2500
        )
        assert kwargs["calibration"] == DepthCalibration(74900, 74900)
        for compact in (True, False):
            table, payload, digest = read_detector_input(
                recording, normalization=kwargs["normalization"], compact=compact
            )
            assert digest == staged["trajectory_sha256"]
            if compact:
                assert payload is None
            else:
                dest = tmp_path / "review/tracks.parquet"
                write_review_tracks(table, dest, unchanged=payload, input_sha256=digest)
                assert sha256(dest) == digest
        with pytest.raises(ValueError, match="Inconsistent"):
            read_detector_input(recording, normalization={}, compact=False)
        return recording.table

    monkeypatch.setattr(entry, capture)
    mode = [] if source == "physical" else ["--normalize"]
    args = parser().parse_args([command, model, "kit", *inputs, *mode, *shared, "--output", "out"])
    initial = vars(args).copy()
    pd.testing.assert_frame_equal(run(args), read_table(tmp_path / "normalized/trajectory3d.parquet"))
    assert vars(args) == initial
    assert raw.is_file() and external.is_file()


def test_inline_normalization_validates_field_and_cleans_up_on_failure(tmp_path, monkeypatch):
    physical_input = write_table(physical(), tmp_path / "obs.csv")
    command = ["infer-triplets", "--model", "kit", "--output", tmp_path / "out", "--event-origin-um", 0]
    options = ["--physical-tracks", physical_input, "--field-width-um", 1000]
    with pytest.raises(ValueError, match="--fps"):
        cli(*command, *options)
    with pytest.raises(ValueError, match="--image-size-px"):
        cli(*command, *options, "--fps", 100, "--image-size-px", 100)
    with pytest.raises(ValueError, match="scaled again"):
        cli(*command, *options, "--fps", 100, "--pixel-pitch-um", 12)
    with pytest.raises(ValueError, match="Use --normalize"):
        cli(*command, "--tracks", physical_input, "--depth-max-um", 5)
    saved = make_run(tmp_path)
    with pytest.raises(ValueError, match="Already normalized"):
        cli(*command, "--normalize", "--link-run", saved, "--fps", 100)

    def fail(*args, **kwargs):
        raise RuntimeError("detector failed")

    monkeypatch.setattr("ra3d.triplet_model.infer_triplets", fail)
    with pytest.raises(RuntimeError, match="detector failed"):
        cli(*command, *options, "--fps", 100)
    assert physical_input.exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "old"),
        ("fps", False),
        ("coordinates", "indices"),
        ("via_micrometres", True),
        ("source_sha256", None),
        ("depth_min_um", None),
        ("depth_max_um", -900),
        ("field_height_um", 0),
        ("event_origin_um", 75100),
    ],
)
def test_broken_normalization_record(tmp_path, field, value):
    folder = make_run(tmp_path)
    file = folder / "ra3d_link.json"
    data = json.loads(file.read_text())
    data["normalization"][field] = value
    write_json(data, file)
    with pytest.raises(ValueError):
        read_link_record(folder)


@pytest.mark.parametrize(
    "options",
    [
        dict(pixel_pitch_um=10),
        dict(via_micrometres=True),
        dict(measurement_first_plane_um=75000),
        dict(depth_min_um=0),
        dict(depth_max_um=100),
        dict(depth_min_um=10, depth_max_um=10),
        dict(field_height_um=np.nan),
    ],
)
def test_invalid_physical_settings_leave_no_output(tmp_path, options):
    file = write_table(physical(), tmp_path / "obs.parquet")
    out = tmp_path / "result"
    with pytest.raises(ValueError):
        normalize_file(
            out, physical_tracks=file, event_origin_um=74900, field_width_um=1000, fps=4000, **options
        )
    assert not out.exists()


def test_inspect_and_review_keep_the_normalized_reference(tmp_path, monkeypatch):
    from flask import Flask

    from ra3d.contact_evidence import inspect_contacts
    from ra3d.physical_tracks import detector_units

    folder = make_run(tmp_path)
    raw, _, info = read_link_record(folder)
    units = detector_units(info)
    result = tmp_path / "predicted"
    proposals = triplet_features(read_table(raw), DepthCalibration(74900, 74900), units)[0]
    p = write_table(
        proposals.assign(candidate_id="a", scene_id=42, score=0.8), result / "predictions.parquet"
    )
    report = dict(
        normalization=info,
        units=vars(units),
        method="triplets",
        scene_id=42,
        rows=1,
        input_tracks_sha256=sha256(raw),
        predictions_sha256=sha256(p),
    )
    write_json(report, result / "run.json")
    assert inspect_contacts(result, raw, tmp_path / "evidence")["rows"] == 1
    shown = []
    monkeypatch.setattr(Flask, "run", lambda self, **kw: shown.append(self.test_client()))
    args = ["review", "--run", result, "--tracks", raw]
    cli(*args)
    detail = shown[0].get("/api/events/a").json
    assert detail["normalized_units"] == vars(units)
    assert [part["track_id"] for part in detail["tracks"]] == [1, 5, 9]
    assert detail["event"]["z_um"] == 400
    with pytest.raises(ValueError, match="without --acquisition"):
        cli(*args, "--acquisition", "sensor.yaml")
    report["units"] = vars(Units())
    write_json(report, result / "run.json")
    with pytest.raises(ValueError, match="Inconsistent"):
        inspect_contacts(result, raw, tmp_path / "broken")
    with pytest.raises(ValueError, match="--link-run"):
        cli(
            "infer-combined",
            "--models",
            "kit",
            "--tracks",
            raw,
            "--output",
            "unused",
            "--event-origin-um",
            74900,
        )


def test_known_grid_allows_narrower_effective_range_and_preserves_the_sensor(tmp_path):
    link = tmp_path / "raw"
    p = write_table(indexed(6.4, 125, 52500), link / "trajectory3d.parquet")
    grid = dict(image_size_px=[768, 640], wavelength_um=0.532, slice_count=512)
    write_json(
        dict(
            trajectory_sha256=sha256(p),
            pixel_pitch_um=6.4,
            slice_spacing_um=125,
            measurement_first_plane_um=52500,
            measurement_grid=grid,
        ),
        link / "ra3d_link.json",
    )
    out = tmp_path / "new"
    cli(
        "normalize-tracks",
        "--link-run",
        link,
        "--event-origin-um",
        74900,
        "--fps",
        4000,
        "--depth-min-um",
        100,
        "--depth-max-um",
        1000,
        "--output",
        out,
    )
    raw, _, info = read_link_record(out)
    assert info["measurement_grid"] == grid
    assert info["field_width_um"] == pytest.approx(4915.2) and info["field_height_um"] == 4096
    assert info["depth_min_um"] == 100 and info["depth_max_um"] == 1000
    assert len(read_table(raw)) == 3
    broken = json.loads((out / "ra3d_link.json").read_text())
    broken["normalization"]["measurement_grid"]["image_size_px"] = [640, 768]
    write_json(broken, out / "ra3d_link.json")
    with pytest.raises(ValueError, match="field-width-um conflicts"):
        read_link_record(out)
    with pytest.raises(ValueError, match="field-width-um"):
        normalize_file(tmp_path / "no-width", physical_tracks=p, event_origin_um=0, fps=4000)
