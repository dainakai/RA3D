"""Compare indexed propagation with the complete frequency grid and phase loop."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from ra3d import acquisition
from ra3d.acquisition import Acquisition, Reconstructor
from ra3d.config import Units
from ra3d._core.optics import (
    index_transfer_grid,
    load_gray2float,
    quadratic_distortion_correction,
    transfer,
    transfer_sqrt_arr,
)
from ra3d._core.padding import mean_pad_complex
from ra3d._core.track_images import crop_with_mean_padding

IDENTITY = np.array([0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=float)


def reference_spectrum(acq, frame, device):
    row = acq.frames.loc[frame]
    primary = torch.from_numpy(load_gray2float(acq.root / row.primary)).to(device)
    amplitude = primary.sqrt()
    wave = amplitude.to(torch.complex64)
    if acq.mode == "dual_phase_retrieval":
        secondary = load_gray2float(acq.root / row.secondary)
        if acq.coefficients is not None:
            secondary = quadratic_distortion_correction(secondary, acq.coefficients)
        other = torch.from_numpy(secondary).to(device).sqrt()
        n = acq.units.image_size_px
        raw = transfer_sqrt_arr(n, acq.wavelength_um, acq.units.pixel_pitch_um, torch.device(device))
        t1 = torch.fft.ifftshift(transfer(acq.phase_distance_um, n, acq.wavelength_um, raw))
        t2 = torch.fft.ifftshift(transfer(-acq.phase_distance_um, n, acq.wavelength_um, raw))
        for _ in range(acq.phase_iterations):
            wave = torch.fft.ifft2(torch.fft.fft2(wave) * t1)
            wave = other * torch.exp(1j * torch.angle(wave))
            wave = torch.fft.ifft2(torch.fft.fft2(wave) * t2)
            wave = amplitude * torch.exp(1j * torch.angle(wave))
    return torch.fft.fft2(mean_pad_complex(wave, acq.padding_px))


def assert_reconstruction(tmp_path: Path, n, mode, coeffs, device):
    rng = np.random.default_rng(13)
    rows = []
    for frame in (3, 5):
        paths = {}
        for camera in ("primary", "secondary"):
            image = rng.integers(0, 256, (n, n), dtype=np.uint8)
            image[::3, 0] = 0
            path = tmp_path / f"{frame}-{camera}.png"
            Image.fromarray(image).save(path)
            paths[camera] = path.name
        rows.append(paths)
    acq = Acquisition(
        tmp_path,
        pd.DataFrame(rows, index=[3, 5]),
        Units(image_size_px=n, pixel_pitch_um=7.1, slice_spacing_um=72.5),
        padding_px=n + 12,
        phase_iterations=4,
        mode=mode,
        coefficients=coeffs,
    )
    acq.validate()
    engine = Reconstructor(acq, device)
    assert engine.prefetch == (device == "cuda")
    for frame in engine._ordered_frames([3, 5]):
        expected = reference_spectrum(acq, frame, device)
        spectrum = engine.frame_fft(frame)
        assert torch.equal(spectrum.view(torch.int32), expected.view(torch.int32))
        assert engine.frame_fft(frame) is spectrum
        for depth in [1, 123.0625, -0.4]:
            distance = acq.reconstruction_start_um + (depth - 1) * acq.units.slice_spacing_um
            tf = torch.fft.ifftshift(transfer(-distance, acq.padding_px, acq.wavelength_um, engine.sqrt))
            wave = torch.fft.ifft2(expected * tf)
            full = (wave.real.square() + wave.imag.square()).clamp_(0, 1)
            expected_image = full[6:-6, 6:-6].cpu().numpy()
            image = engine.intensity(frame, depth)
            assert image.strides == expected_image.strides
            np.testing.assert_array_equal(image.view(np.int32), expected_image.view(np.int32))
            assert image.mean() == expected_image.mean()
            for centers in [[(4, 4)], [(4, 4), (n - 4, n - 4), (n // 2, n // 2)]]:
                crops = engine.interior_crops(frame, depth, centers, 8)
                assert list(crops) == centers
                for key, (patch, x, y) in crops.items():
                    target, x0, y0 = crop_with_mean_padding(image, *key, 8)
                    assert (x, y) == (x0, y0) and patch.flags.c_contiguous
                    np.testing.assert_array_equal(patch.view(np.int32), target.view(np.int32))


@pytest.mark.parametrize(
    "n,mode,coeffs",
    [
        (31, "single_gabor", None),
        (32, "dual_phase_retrieval", IDENTITY),
        (29, "dual_phase_retrieval", IDENTITY + np.eye(12)[0]),
        (16, "dual_phase_retrieval", None),
    ],
)
def test_reconstruction_matches_dense_grid(tmp_path, monkeypatch, n, mode, coeffs):
    calls = []

    def record(image, coefficients):
        calls.append(coefficients)
        return quadratic_distortion_correction(image, coefficients)

    monkeypatch.setattr(acquisition, "quadratic_distortion_correction", record)
    assert_reconstruction(tmp_path, n, mode, coeffs, "cpu")
    assert len(calls) == (2 if coeffs is not None and not np.array_equal(coeffs, IDENTITY) else 0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexed_cuda_reconstruction_matches_dense_cuda(tmp_path):
    assert_reconstruction(tmp_path, 32, "dual_phase_retrieval", IDENTITY, "cuda")


def test_frequency_index_preserves_float32_bits():
    one = np.float32(1.0)
    parts = torch.tensor(
        [[one, -0.0, 0.0], [0.2, np.nextafter(one, 0, dtype=np.float32), 0.2], [one, 0.0, 0.2]]
    )
    unique, index = index_transfer_grid(parts)
    assert len(unique) == 5
    restored = unique.index_select(0, index).view_as(parts)
    assert torch.equal(restored.view(torch.int32), torch.fft.ifftshift(parts).view(torch.int32))


def test_prefetch_caches_repeated_frames_and_surfaces_read_errors_in_order(tmp_path, monkeypatch):
    from threading import current_thread, main_thread

    calls = []
    frames = pd.DataFrame(dict(primary=["a", "b", "c"], secondary=["d", "e", "f"]), index=[2, 4, 9])
    spec = Acquisition(tmp_path, frames, Units(image_size_px=16), padding_px=32, phase_iterations=2)
    engine = Reconstructor(spec, prefetch=True)

    def read(path):
        calls.append((path.name, current_thread() is main_thread()))
        if path.name == "f":
            raise FileNotFoundError(path)
        return np.ones((16, 16), dtype=np.float32)

    monkeypatch.setattr(acquisition, "load_gray2float", read)
    expected = engine.frame_fft(2)
    sequence = engine._ordered_frames([2, 2, 4, 9])
    assert next(sequence) == next(sequence) == 2
    assert engine.frame_fft(2) is expected
    assert next(sequence) == 4
    assert torch.equal(engine.frame_fft(4), expected)
    with pytest.raises(FileNotFoundError):
        next(sequence)
    assert calls == [("a", True), ("d", True), ("b", False), ("e", False), ("c", False), ("f", False)]
    assert engine._frame == 4


def test_segmentation_failure_does_not_advance_the_checkpoint(tmp_path, monkeypatch):
    from ra3d import features

    frames = pd.DataFrame(dict(primary=["example"] * 12))
    spec = Acquisition(tmp_path, frames, Units(image_size_px=32), padding_px=32, mode="single_gabor")
    tracks = pd.DataFrame(
        [(key, t, x, 18, z, 3) for key, x, z in [(1, 5, 1), (2, 10, 2), (3, 15, 3)] for t in frames.index],
        columns=["track_id", "frame", "x", "y", "z", "diameter_px"],
    )
    rows = pd.DataFrame(
        dict(vanished_track_id=[1, 1], survivor_track_id=[2, 3], candidate_frame=11, x_um=1, y_um=1, z_um=1)
    )
    monkeypatch.setattr(acquisition, "load_gray2float", lambda _: np.ones((32, 32), dtype=np.float32))
    reference = features.image_features(rows, tracks, Reconstructor(spec))
    original = features._measure_group
    attempts = []

    def fail(crops, group, counts, areas):
        attempts.append(group[0][0])
        if len(attempts) == 4:
            raise RuntimeError("interrupted mask")
        original(crops, group, counts, areas)

    path = tmp_path / "progress.npz"
    monkeypatch.setattr(features, "_measure_group", fail)
    with pytest.raises(RuntimeError, match="interrupted mask"):
        features.image_features(
            rows, tracks, Reconstructor(spec, prefetch=True), checkpoint_every=1, checkpoint_path=path
        )
    with np.load(path, allow_pickle=False) as saved:
        assert int(saved["frame"]) == 1
        np.testing.assert_array_equal(saved["counts"][:, 0], [1, 1])
    monkeypatch.setattr(features, "_measure_group", original)
    resumed = features.image_features(
        rows, tracks, Reconstructor(spec, prefetch=True), checkpoint_every=1, checkpoint_path=path
    )
    pd.testing.assert_frame_equal(reference, resumed, check_exact=True)


def test_boundary_crops_fall_back_before_propagation():
    from types import SimpleNamespace
    from ra3d.features import _candidate_crops

    class Edge(Reconstructor):
        def __init__(self):
            self.acquisition = SimpleNamespace(units=Units(image_size_px=256))
            self.calls = 0

        def _field(self, frame, z_slice):
            raise AssertionError("Full-plane fallback must not propagate twice")

        def intensity(self, frame, z_slice):
            self.calls += 1
            return np.random.default_rng(4).random((256, 256), dtype=np.float32)

    engine = Edge()
    for key in [(63, 64), (64, 63), (193, 192), (192, 193)]:
        assert engine.interior_crops(1, 0.5, [key], 128) is None
    assert engine.interior_crops(1, 0.5, [(64, 64), (192, 192), (128, 128), (120, 120)], 128) is None
    centers = [(64.4, 64.05), (63.5, 64.5), (192.51, 192.0)]
    group = [(i, SimpleNamespace(x=x, y=y), None) for i, (x, y) in enumerate(centers)]
    results = _candidate_crops(engine, 1, 0.5, group)
    assert engine.calls == 1 and list(results) == [(64, 64), (193, 192)]
    image = engine.intensity(1, 0.5)
    for (x, y), (patch, x0, y0) in results.items():
        target, u, v = crop_with_mean_padding(image, x, y, 128)
        assert (x0, y0) == (u, v)
        np.testing.assert_array_equal(patch, target)


def test_crop_benchmark_reproduces_saved_measurements(tmp_path, monkeypatch):
    from ra3d.io import write_json, write_table
    from ra3d.features import image_features

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from benchmark_image_crops import Profile, benchmark

    frames = range(13)
    rng = np.random.default_rng(21)
    paths = []
    for t in frames:
        file = tmp_path / f"image-{t}.png"
        Image.fromarray(rng.integers(0, 256, size=(256, 256), dtype=np.uint8)).save(file)
        paths.append(file.name)
    pd.DataFrame(dict(frame=frames, primary=paths)).to_csv(tmp_path / "frames.csv", index=False)
    cfg = write_json(
        dict(
            schema_version=1,
            frames="frames.csv",
            units=vars(Units(image_size_px=256)),
            optics=dict(mode="single_gabor", padding_px=320),
        ),
        tmp_path / "acquisition.yaml",
    )
    spec = Acquisition.load(cfg)
    tracks = pd.DataFrame(
        [
            (key, t, x + t, 124.0, z, 3.0)
            for key, x, z in [(1, 85.0, 1.25), (2, 110.0, 1.25), (3, 12.0, 1.75)]
            for t in frames
        ],
        columns=["track_id", "frame", "x", "y", "z", "diameter_px"],
    )
    rows = pd.DataFrame(
        dict(
            vanished_track_id=[1, 1, 2],
            survivor_track_id=[2, 3, 1],
            candidate_frame=[11] * 3,
            x_um=[70.0] * 3,
            y_um=[120.0] * 3,
            z_um=[150.0] * 3,
        )
    )
    source = tmp_path / "run"
    write_table(tracks, source / "tracks.parquet")
    dense = image_features(rows, tracks, Profile(spec, "cpu", True))
    write_table(dense, source / "image_features.parquet")
    out = tmp_path / "report.json"
    report = benchmark(source, cfg, out, 11, 1, "cpu", 1, 1, True)
    assert report["rendered"] == 27 and report["skipped"] == 0
    assert report["results"]["dense"]["counts"]["full_planes"] == 18
    assert report["results"]["crops"]["counts"] == dict(
        full_planes=9, cropped_planes=9, patches=18, returned_float32_pixels=9 * 256**2 + 18 * 128**2
    )
    with pytest.raises(FileExistsError):
        benchmark(source, cfg, out, 11, 1, "cpu", 1, 1, True)
    report = benchmark(source, cfg, tmp_path / "paired.json", 11, 1, "cpu", 1, 1, True, compare_prefetch=True)
    paired = report["results"]
    assert paired["serial"]["counts"] == paired["prefetch"]["counts"]
    assert paired["prefetch"]["counts"]["cropped_planes"] == 9


@pytest.mark.parametrize(
    "command",
    [
        ["features", "--tracks", "data", "--kind", "image", "--candidates", "events"],
        ["infer", "--tracks", "data", "--model", "model"],
        ["prepare-training", "--project", "data"],
    ],
)
def test_prefetch_cli_defaults_and_overrides(command):
    from ra3d.cli import parser

    cli = parser()
    args = [*command, "--output", "out"]
    assert cli.parse_args(args).image_prefetch is None
    assert cli.parse_args([*args, "--image-prefetch"]).image_prefetch is True
    assert cli.parse_args([*args, "--no-image-prefetch"]).image_prefetch is False
