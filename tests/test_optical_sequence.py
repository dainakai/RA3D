"""Generate small physical particle layers without upstream models."""

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import yaml

from ra3d.io import sha256, write_table
from ra3d.simulation.render import HologramSimulator, RenderOptions

example = runpy.run_path(str(Path(__file__).parents[1] / "examples/render_optical_sequence.py"))


def layer():
    return pd.DataFrame(
        {
            "frame": [0, 0, 1],
            "x_um": [64, -8, 60],
            "y_um": [72, 16, 84],
            "z_um": [375, 120, 412],
            "diameter_um": [40, 35, 41],
            "x_px": [999, 999, 999],
            "y_px": [888, 888, 888],
        }
    )


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_physical_render_ignores_old_pixels_and_separates_front_and_first_plane(tmp_path, suffix):
    source = write_table(layer(), tmp_path / f"particles.{suffix}")
    out = tmp_path / "sequence"
    args = [
        "--particles",
        str(source),
        "--output",
        str(out),
        "--pixel-pitch-um",
        "8",
        "--wavelength-um",
        "0.532",
        "--image-size-px",
        "16",
        "--fft-padding-side",
        "24",
        "--volume-front-um",
        "54900",
        "--reconstruction-start-um",
        "52900",
        "--slice-count",
        "523",
        "--slice-spacing-um",
        "200",
        "--minip-slice-step",
        "1",
        "--end-frame",
        "1",
    ]
    example["main"](args)
    record = json.loads((out / "render.json").read_text())
    assert (record["frames"], record["particle_rows"]) == (1, 2)
    assert (record["field_width_um"], record["padded_width_um"]) == (128, 192)
    assert record["particles_sha256"] == sha256(source)
    assert record["event_origin_um"] == 54900
    assert record["acquisition_sha256"] == sha256(out / "holod3.yaml")
    config = yaml.safe_load((out / "holod3.yaml").read_text())
    assert config["description"] and config["mode"] == "dual_phase_retrieval"
    assert config["optics"] == dict(
        wavelength_um=0.532,
        pixel_pitch_um=8,
        image_size_px=16,
        phase_retrieval_distance_um=21450,
        reconstruction_start_um=52900,
        slice_spacing_um=200,
        slice_count=523,
    )
    assert config["reconstruction"]["minip_slice_step"] == 1
    assert record["manifest_sha256"] == sha256(out / "images-sha256.json")
    hashes = json.loads((out / "images-sha256.json").read_text())
    assert len(hashes) == 2
    # The second particle lies outside the crop but still affects the optical field.
    physical = layer().iloc[:2].assign(x_px=[8, -1], y_px=[9, 2])
    engine = HologramSimulator(
        RenderOptions(
            image_size_px=16,
            propagation_size_px=24,
            pixel_pitch_um=8,
            wavelength_um=0.532,
            primary_front_um=54900,
            secondary_front_um=76350,
        )
    )
    for role, expected in zip(("primary", "secondary"), engine.render(physical), strict=True):
        name = config["frames"][role + "_holograms"] + "/000001.png"
        assert hashes[name] == sha256(out / name)
        with Image.open(out / name) as image:
            np.testing.assert_array_equal(np.asarray(image), np.rint(expected).astype(np.uint8))
    with pytest.raises(FileExistsError, match="new output"):
        example["main"](args)


@pytest.mark.parametrize(
    "extra,reason",
    [
        (["--wavelength-um", "532"], "wavelength"),
        (["--camera-separation-um", "nan"], "positive physical"),
        (["--pixel-pitch-um", "0"], "positive physical"),
        (["--slice-count", "1"], "at least two"),
        (["--minip-slice-step", "0"], "positive image size"),
        (["--end-frame", "3"], "all frames"),
    ],
)
def test_render_catches_unit_and_interval_errors(tmp_path, extra, reason):
    source = write_table(layer(), tmp_path / "particles.csv")
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match=reason):
        example["main"](["--particles", str(source), "--output", str(out), *extra])
    assert not out.exists()


def test_physical_series_does_not_renumber_frames(tmp_path):
    source = write_table(layer().assign(frame=[0, 0, 2]), tmp_path / "skipped.csv")
    with pytest.raises(ValueError, match="without gaps"):
        example["positions"](source, 10, 74900, None)
