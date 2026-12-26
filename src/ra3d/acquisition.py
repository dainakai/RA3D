"""Explicit, portable image-pair manifest for collision features and visual review."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ._core.optics import (
    load_gray2float,
    quadratic_distortion_correction,
    transfer_sqrt_arr,
    index_transfer_grid,
    transfer,
    phase_retrieval_holo,
)
from ._core.padding import mean_pad_complex
from .config import Units
from .io import read_table, require_columns, require_integer, require_unique


_IDENTITY_CALIBRATION = (0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)


@dataclass
class Acquisition:
    root: Path
    frames: pd.DataFrame
    units: Units
    wavelength_um: float = 0.6328
    phase_distance_um: float = 56300.0
    reconstruction_start_um: float = 61650.0
    padding_px: int = 2048
    phase_iterations: int = 12
    coefficients: np.ndarray | None = None
    mode: str = "dual_phase_retrieval"

    @classmethod
    def load(cls, path: str | Path) -> Acquisition:
        path = Path(path).resolve()
        config = yaml.safe_load(path.read_text())
        if config.get("schema_version") != 1:
            raise ValueError("Acquisition schema_version must be 1; see docs/custom-data.md")
        units = Units(**config["units"])
        frame_path = path.parent / config["frames"]
        frames = read_table(frame_path)
        require_columns(frames, ["frame", "primary"], name="frames")
        require_integer(frames, ["frame"], name="frames")
        require_unique(frames, ["frame"], name="frames")
        if frames.empty:
            raise ValueError("Acquisition frame manifest is empty")
        optics = config.get("optics", {})
        coefficients = optics.pop("calibration_coefficients", None)
        if isinstance(coefficients, str):
            coefficients = np.loadtxt(path.parent / coefficients)
            if coefficients.ndim == 2:
                coefficients = coefficients[:, 0]
        result = cls(
            path.parent,
            frames.set_index("frame"),
            units,
            coefficients=None if coefficients is None else np.asarray(coefficients, dtype=float),
            **optics,
        )
        result.validate()
        return result

    def validate(self, *, check_files: bool = True) -> dict:
        if self.mode not in {"dual_phase_retrieval", "single_gabor"}:
            raise ValueError("mode must be dual_phase_retrieval or single_gabor")
        if self.mode == "dual_phase_retrieval":
            require_columns(self.frames, ["secondary"], name="frames")
        if self.padding_px < self.units.image_size_px or (self.padding_px - self.units.image_size_px) % 2:
            raise ValueError("padding_px must permit a centered integer crop of image_size_px")
        if self.phase_iterations < 1 or self.wavelength_um <= 0:
            raise ValueError("phase_iterations and wavelength_um must be positive")
        if self.coefficients is not None and (
            self.coefficients.shape != (12,) or not np.isfinite(self.coefficients).all()
        ):
            raise ValueError("Calibration requires exactly 12 finite coefficients")
        if check_files:
            for col in ["primary"] + (["secondary"] if self.mode == "dual_phase_retrieval" else []):
                for value in self.frames[col]:
                    if not (self.root / str(value)).is_file():
                        raise FileNotFoundError(f"Missing {col} image: {value}")
        return {"frames": len(self.frames), "mode": self.mode, "units": vars(self.units)}


class Reconstructor:
    """Reuse a phase-retrieved FFT for all candidate depths in one frame.

    During image feature extraction, prefetch enables one frame reader and one
    segmentation worker. It defaults to on for CUDA and off for CPU. Direct
    calls to intensity() and frame_fft() always read frames on demand.
    """

    def __init__(self, acquisition: Acquisition, device: str = "cpu", *, prefetch: bool | None = None):
        self.acquisition = acquisition
        self.device = torch.device(device)
        self.prefetch = self.device.type == "cuda" if prefetch is None else prefetch
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; use --device cpu")
        a = acquisition
        self.sqrt = transfer_sqrt_arr(a.padding_px, a.wavelength_um, a.units.pixel_pitch_um, self.device)
        self._transfer_values, self._transfer_indices = index_transfer_grid(self.sqrt)
        base = transfer_sqrt_arr(a.units.image_size_px, a.wavelength_um, a.units.pixel_pitch_um, self.device)
        self.forward = transfer(a.phase_distance_um, a.units.image_size_px, a.wavelength_um, base)
        self.inverse = transfer(-a.phase_distance_um, a.units.image_size_px, a.wavelength_um, base)
        self._frame = None
        self._fft = None

    def _read_images(self, frame):
        a = self.acquisition
        if frame not in a.frames.index:
            raise KeyError(f"Frame {frame} is absent from the acquisition manifest")
        row = a.frames.loc[frame]
        primary = load_gray2float(a.root / str(row.primary))
        if primary.shape != (a.units.image_size_px, a.units.image_size_px):
            raise ValueError(f"Unexpected image dimensions for frame {frame}: {primary.shape}")
        secondary = None
        if a.mode == "dual_phase_retrieval":
            secondary = load_gray2float(a.root / str(row.secondary))
            if tuple(secondary.shape) != tuple(primary.shape):
                raise ValueError("Primary and secondary image dimensions differ")
            if a.coefficients is not None and not np.array_equal(a.coefficients, _IDENTITY_CALIBRATION):
                secondary = quadratic_distortion_correction(secondary, a.coefficients)
        return primary, secondary

    def _reconstruct(self, frame, primary, secondary):
        a = self.acquisition
        primary = torch.from_numpy(primary).to(self.device)
        if secondary is not None:
            wave = phase_retrieval_holo(
                primary,
                torch.from_numpy(secondary).to(self.device),
                self.forward,
                self.inverse,
                a.phase_iterations,
                "torch",
            )
        else:
            wave = torch.sqrt(primary).to(torch.complex64)
        self._fft = torch.fft.fft2(mean_pad_complex(wave, a.padding_px))
        self._frame = frame
        return self._fft

    def frame_fft(self, frame: int):
        if self._frame == frame:
            return self._fft
        return self._reconstruct(frame, *self._read_images(frame))

    def _ordered_frames(self, frames):
        """Decode at most one requested frame ahead while CUDA processes the current pair."""
        if not self.prefetch or len(frames) < 2:
            yield from frames
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ra3d-read") as pool:
            pending = None
            for i, frame in enumerate(frames):
                images = None
                if frame != self._frame:
                    images = pending.result() if pending is not None else self._read_images(frame)
                pending = None
                if i + 1 < len(frames) and frames[i + 1] != frame:
                    pending = pool.submit(self._read_images, frames[i + 1])
                if images is not None:
                    self._reconstruct(frame, *images)
                    del images
                yield frame

    def _field(self, frame: int, z_slice: float):
        a = self.acquisition
        spectrum = self.frame_fft(frame)
        distance = a.reconstruction_start_um + (float(z_slice) - 1) * a.units.slice_spacing_um
        values = transfer(-distance, a.padding_px, a.wavelength_um, self._transfer_values)
        tf = values.index_select(0, self._transfer_indices).view(a.padding_px, a.padding_px)
        field = torch.fft.ifft2(spectrum * tf)
        offset = (a.padding_px - a.units.image_size_px) // 2
        center = slice(offset, offset + a.units.image_size_px)
        return field, center

    def intensity(self, frame: int, z_slice: float) -> np.ndarray:
        field, center = self._field(frame, z_slice)
        crop = field[center, center]
        # Keep the original padded strides on CPU. Changing them alters NumPy's
        # float32 reduction order for the mean used by boundary crops.
        intensity = torch.zeros(field.shape, dtype=field.real.dtype, device=field.device)[center, center]
        torch.add(crop.real.square(), crop.imag.square(), out=intensity)
        return intensity.clamp_(0, 1).cpu().numpy()

    def interior_crops(self, frame, z_slice, centers, size):
        """Compute only the requested intensities when no crop needs a full-image padding mean.

        Centers are unique, rounded pixel coordinates. Return None before propagation for
        a boundary or dense request so the caller can use the original full-plane path.
        """
        n = self.acquisition.units.image_size_px
        if not centers or size <= 0 or len(centers) * size**2 >= n**2:
            return None
        half = size // 2
        origins = [(x - half, y - half) for x, y in centers]
        if any(x < 0 or y < 0 or x + size > n or y + size > n for x, y in origins):
            return None
        field, center = self._field(frame, z_slice)
        wave = field[center, center]
        views = [wave[y : y + size, x : x + size] for x, y in origins]
        batch = views[0].unsqueeze(0) if len(views) == 1 else torch.stack(views)
        # Retain the two separate squares and clamping of intensity(). Only
        # transfer the small real patches from the device, in one copy.
        data = (batch.real.square() + batch.imag.square()).clamp_(0, 1).contiguous().cpu().numpy()
        return {
            key: (patch, float(x), float(y))
            for key, (x, y), patch in zip(centers, origins, data, strict=True)
        }
