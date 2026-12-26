from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import runpy
import threading

import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_coeffs

from ra3d.cli import parser, run
from ra3d.smoothing import PolynomialTracks, SmoothingOptions, savgol_reflected, smooth_tracks


def _observations():
    rng = np.random.default_rng(412)
    lengths = np.array([1, 2, 3, 6, 7, 8, 34, 57, 150])
    track = np.repeat(np.arange(len(lengths)), lengths)
    frame = np.concatenate([np.arange(n) * 2 + j for j, n in enumerate(lengths)])
    z = 160.0 + track + frame * 0.75 - frame**2 / 5000 + rng.normal(0, 0.04, len(frame))
    z[-15] -= 70.0
    return pd.DataFrame(
        dict(track_id=track * 11, frame=frame, x=frame + 1.5, y=frame * 0.2, z=z, diameter_px=5.0)
    ).sample(frac=1, random_state=21)


@pytest.mark.parametrize("degree", [1, 2])
def test_polynomial_statistics_preserve_observation_and_degree_order(degree):
    p = PolynomialTracks(_observations(), SmoothingOptions(degree=degree))
    rng = np.random.default_rng(98)
    weights = 10.0 ** rng.uniform(-6, 6, len(p.z))
    width = degree + 1
    beta = rng.normal(size=(p.n, width))
    design = np.column_stack([p.tau**k for k in range(width)])
    original_beta = beta.copy()
    expected = np.sum(design * beta[p.group], axis=1)
    np.testing.assert_array_equal(p.prediction(beta), expected)
    np.testing.assert_array_equal(p.prediction(beta, squared_residual=True), (p.z - expected) ** 2)
    np.testing.assert_array_equal(beta, original_beta)
    matrices, rhs = p.systems(weights)
    for j in range(width):
        expected = np.bincount(p.group, weights * design[:, j] * p.z)
        np.testing.assert_array_equal(rhs[:, j], expected)
        for k in range(j, width):
            term = np.bincount(p.group, weights * design[:, j] * design[:, k])
            np.testing.assert_array_equal(matrices[:, j, k], p.precision[j, k] + term)
            np.testing.assert_array_equal(matrices[:, j, k], matrices[:, k, j])


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("one_long_track", [False, True])
def test_parallel_polynomial_systems_preserve_whole_tracks(monkeypatch, degree, one_long_track):
    from ra3d import smoothing

    monkeypatch.setattr(smoothing, "_OBSERVATION_BLOCK", 27)
    data = _observations()
    if one_long_track:
        data = data[data.track_id == data.track_id.max()]
    p = PolynomialTracks(data, SmoothingOptions(degree=degree))
    assert "_track_blocks" not in vars(p)
    rng = np.random.default_rng(37)
    with ThreadPoolExecutor(3) as pool:
        for _ in range(2):
            weight = 10.0 ** rng.uniform(-6, 6, len(p.z))
            matrix, rhs = p.systems(weight)
            parallel, values = p.systems(weight, pool=pool)
            np.testing.assert_array_equal(matrix, parallel)
            np.testing.assert_array_equal(rhs, values)
    blocks = p._track_blocks
    assert (len(blocks) == 1) == one_long_track
    assert blocks[0][0].start == 0 and blocks[-1][0].stop == len(p.z)
    for rows, tracks, groups in blocks:
        assert rows.start == p.starts[tracks.start]
        np.testing.assert_array_equal(np.bincount(groups), p.lengths[tracks])


def test_reflected_filters_respect_shorter_windows_and_derivative_order():
    for n, window, order in [(6, 7, 2), (3, 11, 4), (16, 11, 4), (17, 5, 1), (6, 7, 2)]:
        y = np.cos(np.arange(n)) + 0.1
        w = min(n - (n % 2 == 0), window)
        padded = np.pad(y, w // 2, mode="reflect", reflect_type="odd")
        for derivative in (1, 0):
            kernel = savgol_coeffs(w, min(w - 2, order), deriv=derivative)
            expected = np.convolve(padded, kernel, mode="valid")
            np.testing.assert_array_equal(savgol_reflected(y, window, order, derivative), expected)


def test_final_residuals_use_updated_parameters_even_at_iteration_limit():
    table = _observations()
    short = SmoothingOptions(selection="fixed", em_max_iter=1)
    for options in (short, replace(short, em_max_iter=35)):
        smooth, audit = smooth_tracks(table, options)
        state = audit["fit"]
        residual = table.sort_values(["track_id", "frame"]).z.to_numpy() - smooth.z.to_numpy()
        mix = state["pi_out"]
        v0, v1 = state["sigma2_normal"], state["sigma2_outlier"]
        normal = np.log(1 - mix + 1e-12) - 0.5 * np.log(2 * np.pi * v0) - 0.5 * residual**2 / v0
        outlier = np.log(mix + 1e-12) - 0.5 * np.log(2 * np.pi * v1) - 0.5 * residual**2 / v1
        np.testing.assert_array_equal(smooth.postOutProb, np.exp(outlier - np.logaddexp(normal, outlier)))


def _scientific_fields(audit):
    tuning = audit["tuning"]

    def untimed(row):
        return {k: v for k, v in row.items() if k != "seconds"}

    return {
        **{name: audit[name] for name in ("options", "fit")},
        "selected": untimed(tuning["selected"]),
        "trials": [untimed(trial) for trial in tuning["candidates"]],
        "minimum": tuning["minimum_objective"],
    }


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_parallel_selection_and_ordered_progress_match_serial(backend):
    if backend == "native":
        pytest.importorskip("ra3d._native")
    table = _observations()
    reference, audit = smooth_tracks(table)
    callbacks = []
    caller = threading.get_ident()

    def report(row):
        assert threading.get_ident() == caller
        if row["stage"] == "smoothing_selection":
            callbacks.append((row["candidate"], row["total"], row["objective"]))

    result, parallel = smooth_tracks(table, backend=backend, cpu_threads=4, progress=report)
    assert parallel["selection_workers"] == 4
    assert parallel.get("backend", "numpy") == backend
    assert callbacks == [(i, 24, c["objective"]) for i, c in enumerate(audit["tuning"]["candidates"], 1)]
    assert _scientific_fields(audit) == _scientific_fields(parallel)
    pd.testing.assert_frame_equal(reference, result, check_exact=True)


def test_smooth_cli_writes_the_requested_execution_settings(tmp_path):
    source, target = tmp_path / "raw.parquet", tmp_path / "filtered.parquet"
    _observations().to_parquet(source, index=False)
    args = parser().parse_args(
        ["smooth", "--tracks", str(source), "--output", str(target), "--cpu-threads", "2"]
    )
    assert args.backend == "numpy"
    summary = run(args)
    audit = json.loads(target.with_suffix(".smoothing.json").read_text())
    assert audit["fit"] == summary and audit["selection_workers"] == 2
    assert audit["fit_workers"] == 1
    expected, reference = smooth_tracks(_observations())
    pd.testing.assert_frame_equal(pd.read_parquet(target), expected, check_exact=True)
    assert _scientific_fields(audit) == _scientific_fields(reference)


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("selection", ["fixed", "auto"])
def test_parallel_depth_fit_preserves_steps_and_values(monkeypatch, backend, selection):
    if backend == "native":
        pytest.importorskip("ra3d._native")
    from ra3d import smoothing

    monkeypatch.setattr(smoothing, "_OBSERVATION_BLOCK", 64)
    raw = _observations()
    assert len(raw) % 64 and raw.groupby("track_id").size().max() > 64
    settings = SmoothingOptions(selection=selection, degree=1, em_max_iter=16)
    expected_steps, steps = [], []
    expected, reference = smooth_tracks(raw, settings, expected_steps.append, backend=backend)
    actual, audit = smooth_tracks(raw, settings, steps.append, backend=backend, cpu_threads=3)
    assert audit["fit_workers"] == 3
    assert audit["selection_workers"] == (3 if selection == "auto" else 0)
    assert [s for s in steps if s["stage"] == "z_gmm"] == [s for s in expected_steps if s["stage"] == "z_gmm"]
    assert audit["options"] == reference["options"] and audit["fit"] == reference["fit"]
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_parallel_depth_fit_propagates_errors(monkeypatch):
    from ra3d import smoothing

    monkeypatch.setattr(smoothing, "_OBSERVATION_BLOCK", 64)

    def fail(*args):
        raise RuntimeError("Failed probability update")

    monkeypatch.setattr(smoothing, "_posterior", fail)
    with pytest.raises(RuntimeError, match="Failed probability update"):
        smooth_tracks(_observations(), SmoothingOptions(selection="fixed"), cpu_threads=2)


def test_smoothing_rejects_invalid_execution_choices():
    table = _observations()
    for threads in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            smooth_tracks(table, cpu_threads=threads)
    with pytest.raises(ValueError, match="numpy or native"):
        smooth_tracks(table, backend="unknown")
    if find_spec("ra3d._native") is None:
        with pytest.raises(RuntimeError, match="RA3D_BUILD_NATIVE"):
            smooth_tracks(table, backend="native")


def test_benchmark_confirms_the_serial_selection_and_preserves_existing_reports(tmp_path):
    benchmark = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "benchmark_smoothing.py"))[
        "benchmark"
    ]
    source = tmp_path / "input.parquet"
    _observations().to_parquet(source, index=False)
    arguments = dict(tracks=source, backend="numpy", repeats=1)
    first = benchmark(**arguments, cpu_threads=1, output=tmp_path / "serial.json")
    second = benchmark(**arguments, cpu_threads=2, output=tmp_path / "two.json")
    assert first["smoothed_values_sha256"] == second["smoothed_values_sha256"]
    assert first["tuning"] == second["tuning"] and len(first["tuning"]["candidates"]) == 24
    assert first["wall_seconds"] == [first["median_seconds"]]
    with pytest.raises(FileExistsError):
        benchmark(**arguments, cpu_threads=2, output=tmp_path / "two.json")
