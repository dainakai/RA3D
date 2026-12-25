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
    for frame in (3, 5):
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
