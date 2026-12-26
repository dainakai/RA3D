"""Synthetic checks for the paired tracking benchmark and exported identity map."""

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest


api = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "audit_tracking.py"))


def test_assignment_maximizes_count_before_distance_and_never_reuses_a_row():
    # Greedy nearest-first would use the middle observation for particle 1
    # and miss particle 2. Only one allocation matches both within the gate.
    truth = pd.DataFrame({"frame": [0, 0, 1], "x_px": [0.0, 1.5, 5.0], "y_px": 0.0})
    rows = pd.DataFrame({"frame": [0, 0, 0], "x": [0.6, -1.0, 5.0], "y": 0.0})
    match, reverse = api["assign"](truth, rows, 0, 2, 1.0)
    assert match.tolist() == [1, 0, -1] and reverse.tolist() == [1, 0, -1]


def test_lag_pairs_compare_exact_frames_with_sparse_ids_and_gaps():
    rng = np.random.default_rng(4711)
    rows = [(i, t) for i in (2, 270001, 999999999999) for t in range(140) if rng.random() < 0.55]
    table = pd.DataFrame(rows, columns=["id", "frame"]).sample(frac=1, random_state=5).reset_index(drop=True)
    lookup = {tuple(row): i for i, row in enumerate(table.to_numpy())}
    for lag in (1, 10, 30, 100):
        source, target = api["edges"](table, "id", lag)
        expected = {(idx, lookup[k, f + lag]) for (k, f), idx in lookup.items() if (k, f + lag) in lookup}
        assert set(zip(source, target, strict=True)) == expected


def example():
    truth = pd.DataFrame(
        {
            "particle_id": [101, 202, 101, 202, 101, 202],
            "frame": [0, 0, 1, 1, 10, 10],
            "x_px": [5.0, 15.0] * 3,
            "y_px": 0.0,
            "z_um": [50.0, 450.0] * 3,
            "diameter_um": 20.0,
        }
    )
    reference = pd.DataFrame(
        {
            "track_id": [1, 2] * 3,
            "frame": truth.frame,
            "x": truth.x_px,
            "y": truth.y_px,
            "z": [2.5, 6.5] * 3,
            "diameter_px": 2.0,
        }
    )
    phase = reference.assign(z=reference.z - 1, diameter_px=2.1).drop(index=3)
    phase.loc[phase.frame.eq(1), "track_id"] = 3
    return truth, {"frozen": reference, "phase": phase}


def compare(truth, tables, gate=1.0):
    return api["compare"](
        truth,
        tables,
        {"frozen": 400.0, "phase": 500.0},
        front=500.0,
        pitch=10.0,
        dz=100.0,
        slices=6,
        start=0,
        stop=11,
        gate=gate,
    )


def test_common_errors_mapping_and_missing_link_denominators():
    truth, tables = example()
    result, mapping = compare(truth, tables)
    assert len(mapping) == 5 and mapping.source_particle_id.tolist() == [101, 202, 101, 101, 202]
    assert mapping.observed_track_id.tolist() == [1, 2, 3, 1, 2]
    assert result["truth_observations"] == 6 and result["common_observations"] == 5
    paper, phase = result["methods"]["frozen"], result["methods"]["phase"]
    for method in (paper, phase):
        assert method["common"]["depth_um"]["mae"] == 0.0
        assert method["common_in_shared_z_range"]["n"] == 3
        assert method["common_outside_shared_z_range"]["n"] == 2
    assert phase["common"]["diameter_um"]["mae"] == pytest.approx(1.0)
    assert paper["adjacent_links"]["recall"] == 1.0
    assert phase["adjacent_links"]["true_edges"] == 2
    assert phase["adjacent_links"]["common_true_edges"] == 1
    assert phase["adjacent_links"]["recall"] == 0.0
    assert phase["adjacent_links"]["precision"] is None
    assert phase["endpoint_pairs"]["10"]["correct_edges"] == 2
    assert phase["endpoint_pairs"]["100"]["recall"] is None


def test_no_common_particles_has_no_error_estimate_and_invalid_tables_fail():
    truth, tables = example()
    tables["phase"]["x"] += 80
    result, mapping = compare(truth, tables)
    assert mapping.empty and result["methods"]["frozen"]["common"]["depth_um"] == {"n": 0}
    with pytest.raises(ValueError, match="gate"):
        compare(truth, tables, gate=np.inf)
    with pytest.raises(ValueError, match="duplicate"):
        compare(pd.concat([truth, truth]), tables)
    with pytest.raises(ValueError, match="development"):
        api["audit"](None, 260745, None, None, None)


def make_release(tmp_path, split, seed):
    from ra3d.io import sha256, write_json, write_table

    run, link = tmp_path / "run", tmp_path / "link"
    scene = f"{split}/seed{seed}"
    ids = np.arange(200)
    truth = pd.DataFrame(
        {
            "particle_id": ids,
            "frame": 0,
            "x_px": ids * 4.0,
            "y_px": 2.0,
            "z_um": 50.0,
            "diameter_um": 10.0,
            "center_in_volume": 1,
        }
    )
    tracks = pd.DataFrame(
        {"track_id": ids + 500, "frame": 0, "x": truth.x_px, "y": truth.y_px, "z": 1.5, "diameter_px": 1.0}
    )
    write_table(truth, tmp_path / "labels" / scene / "particles.parquet")
    write_table(tracks.assign(z=101.5), tmp_path / "tracking" / scene / "trajectory3d.parquet")
    write_table(tracks, link / "trajectory3d.parquet")
    write_json(
        {
            "acquisition": f"ra3d-{seed}",
            "selected_frames": 1,
            "detector": "yolo",
            "phase_retrieval_iterations": 3,
            "optics": {
                "pixel_pitch_um": 10,
                "slice_spacing_um": 100,
                "slice_count": 1024,
                "reconstruction_start_um": 74900,
            },
            "performance_options": {"rim_correction": True, "fft_padding_side": 1536},
        },
        run / "pipeline_summary.json",
    )
    (run / "frame_stats.csv").write_text("frame,file,n_detections\n0,000001.png,200\n")
    meta = {
        "pipeline_summary_sha256": sha256(run / "pipeline_summary.json"),
        "trajectory_sha256": sha256(link / "trajectory3d.parquet"),
        "sha256": "x",
        "depth_source": "slice_refined",
        "diameter_source": "final_diameter_um",
        "depth_repair": "off",
        "pixel_pitch_um": 10,
        "slice_spacing_um": 100,
        "observations": 200,
    }
    write_json(meta, link / "ra3d_link.json")
    return run, link, tracks, ids


def test_validation_requires_explicit_split_and_cannot_enter_development_pool(tmp_path):
    run, link, _, ids = make_release(tmp_path, "validation", 260745)
    output = tmp_path / "metrics"
    args = ["--data", str(tmp_path), "--run", str(run), "--link", str(link), "--output", str(output)]
    for selection in [[], ["--scene", "260745"], ["--scene", "260740", "--published-validation"]]:
        with pytest.raises(SystemExit):
            api["main"]([*args, *selection])
    with pytest.raises(ValueError, match="requires scene"):
        api["audit"](tmp_path, 260740, run, link, output, published_validation=True)
    with pytest.raises(ValueError, match="acquisition"):
        api["main"]([*args, "--scene", "260740"])
    assert not output.exists()
    api["main"]([*args, "--published-validation"])
    data = json.loads((output / "tracking.json").read_text())
    assert data["seed"] == 260745 and data["split"] == "validation" and data["use"] == "evaluation only"
    assert data["common_observations"] == 200
    assert pd.read_parquet(output / "mapping.parquet").source_particle_id.tolist() == ids.tolist()
    summarize = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "summarize_tracking.py"))[
        "summarize"
    ]
    with pytest.raises(ValueError, match="development"):
        summarize([data])


def test_development_audit_checks_provenance_and_exports_mapping(tmp_path):
    from ra3d.io import sha256, write_json, write_table

    run, link, tracks, ids = make_release(tmp_path, "train", 260740)
    output = tmp_path / "metrics"
    audit = api["audit"](tmp_path, 260740, run, link, output)
    assert audit["common_observations"] == 200 and audit["depth_source"] == "slice_refined"
    assert pd.read_parquet(output / "mapping.parquet").source_particle_id.tolist() == ids.tolist()
    assert audit["methods"]["phase"]["common"]["depth_um"]["mae"] == 0.0
    assert audit["methods"]["frozen"]["common"]["depth_um"]["mae"] == 0.0
    # The control has the same optics as the published tracks. It misses one
    # particle. The aligned mapping still retains every aligned detection.
    control_tracks = tmp_path / "control.parquet"
    write_table(tracks.iloc[1:].assign(z=101.5), control_tracks)
    control = tmp_path / "control.json"
    control_data = dict(
        audit,
        reconstruction_first_um={"frozen": 64900.0, "phase": 64900.0},
        trajectory_sha256={"frozen": audit["trajectory_sha256"]["frozen"], "phase": sha256(control_tracks)},
    )
    write_json(control_data, control)
    with pytest.raises(ValueError, match="both"):
        api["audit"](tmp_path, 260740, run, link, tmp_path / "no-pair", control_audit=control)
    options = dict(control_audit=control, control_tracks=control_tracks)
    new = tmp_path / "triple"
    result = api["audit"](tmp_path, 260740, run, link, new, **options)
    assert result["common_observations"] == 199
    assert len(pd.read_parquet(new / "mapping.parquet")) == 200
    for r in result["methods"].values():
        assert r["common"]["depth_um"]["n"] == 199 and r["common"]["depth_um"]["mae"] == 0.0
    summarize = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "summarize_tracking.py"))[
        "summarize"
    ]
    assert summarize([result])["methods"]["control"]["common"]["n"] == 199
    with pytest.raises(ValueError, match="same measurement"):
        summarize([result, dict(audit, seed=260741)])
    write_json(dict(control_data, depth_repair="split"), control)
    with pytest.raises(ValueError, match="depth_repair"):
        api["audit"](tmp_path, 260740, run, link, tmp_path / "invalid-control", **options)
    write_json(control_data, control)
    write_table(tracks, control_tracks)
    with pytest.raises(ValueError, match="checksum"):
        api["audit"](tmp_path, 260740, run, link, tmp_path / "bad-hash", **options)
    write_table(tracks.assign(z=2.0), link / "trajectory3d.parquet")
    with pytest.raises(ValueError, match="checksum"):
        api["audit"](tmp_path, 260740, run, link, tmp_path / "metrics2")
    (run / "pipeline_summary.json").write_text("{}")
    with pytest.raises(ValueError, match="detector summary"):
        api["audit"](tmp_path, 260740, run, link, tmp_path / "metrics3")


def test_pooling_weights_observations_and_rejects_mixed_measurement_settings():
    from copy import deepcopy

    summarize = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "summarize_tracking.py"))[
        "summarize"
    ]
    truth, tables = example()
    first, _ = compare(truth, tables)
    first.update(
        seed=260740,
        depth_repair="split",
        depth_source="rim_z_um",
        diameter_source="rim_diameter_um",
        phase_detector="yolo",
        phase_iterations=3,
        phase_fft_padding=1536,
        frozen_track_context="full-scene",
        truth_sha256="a",
        trajectory_sha256={"frozen": "b", "phase": "c"},
    )
    second = deepcopy(first)
    second["seed"] = 260741
    second["common_observations"] = 1
    for method in second["methods"].values():
        method["common"].update(n=1, depth_um={"n": 1, "mae": 24.0}, diameter_um={"n": 1, "mae": 7.0})
    metrics = summarize([second, first])
    assert metrics["seeds"] == [260740, 260741]
    assert metrics["common_observations"] == 6
    assert metrics["methods"]["phase"]["common"]["depth_um_mae"] == 4.0
    assert metrics["methods"]["phase"]["common"]["diameter_um_mae"] == pytest.approx(2.0)
    assert metrics["methods"]["phase"]["endpoint_pairs"]["100"]["recall"] is None
    with pytest.raises(ValueError, match="distinct"):
        summarize([first, first])
    second["depth_source"] = "slice_refined"
    with pytest.raises(ValueError, match="depth_source"):
        summarize([first, second])
