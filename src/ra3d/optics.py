"""Inspect the physical coverage of a HoloD3 grid without opening its frame sources."""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

from .io import write_json
from .tracks import measurement_grid, optical_number


def _acquisition(raw):
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            fields = super().construct_mapping(node, deep=deep)
            if len(fields) != len(node.value):
                raise ValueError("Duplicate key in HoloD3 acquisition YAML")
            return fields

    try:
        config = yaml.load(raw, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid HoloD3 acquisition YAML") from exc
    if (
        not isinstance(config, dict)
        or type(config.get("schema_version")) is not int
        or config["schema_version"] != 1
    ):
        raise ValueError("Expected a HoloD3 schema_version 1 acquisition")
    if config.get("mode") not in ("dual_phase_retrieval", "single_gabor"):
        raise ValueError("Expected dual_phase_retrieval or single_gabor")
    for key in ("name", "description", "frames", "optics"):
        if key not in config:
            raise ValueError(f"Missing HoloD3 acquisition field {key}")
    frames = config["frames"]
    if not isinstance(frames, dict) or not frames.get("primary_holograms"):
        raise ValueError("Expected frames.primary_holograms")
    if config["mode"] == "dual_phase_retrieval":
        if not frames.get("secondary_holograms"):
            raise ValueError("Dual phase retrieval requires frames.secondary_holograms")
    elif frames.get("secondary_holograms") is not None:
        raise ValueError("Omit frames.secondary_holograms for single_gabor")
    return config


def _geometry(optics):
    grid = measurement_grid(optics)
    for field in ("wavelength_um", "image_size_px", "slice_count"):
        if field not in grid:
            raise ValueError(f"Missing optics.{field}")
    size = grid["image_size_px"]
    if isinstance(size, int):
        grid["image_size_px"] = [size, size]
    for field in ("pixel_pitch_um", "reconstruction_start_um", "slice_spacing_um"):
        grid[field] = optical_number(
            optics.get(field), f"optics.{field}", positive=field != "reconstruction_start_um"
        )
    return grid


def _target(lo, hi, start, end, step, origin):
    # Decimal arithmetic avoids adding a whole extra plane at e.g. 0.3 / 0.1.
    left = Decimal(str(optical_number(lo, "--depth-min-um")))
    right = Decimal(str(optical_number(hi, "--depth-max-um")))
    if left >= right:
        raise ValueError("Expected --depth-min-um < --depth-max-um")
    extent = right - left
    near = max(0, start - left)
    far = max(0, right - end)
    before = math.ceil(near / step)
    after = math.ceil(far / step)
    return dict(
        depth_min_um=float(left),
        depth_max_um=float(right),
        covered=not (before or after),
        shared_span_um=float(max(0, min(right, end) - max(left, start))),
        missing_near_um=float(min(extent, near)),
        missing_far_um=float(min(extent, far)),
        extra_planes_near=before,
        extra_planes_far=after,
        extended_start_um=float(origin + start - before * step),
        extended_end_um=float(origin + end + after * step),
    )


def _check_summary(directory, digest, mode, grid, spacing, span):
    raw = (Path(directory) / "pipeline_summary.json").read_bytes()
    summary = json.loads(raw)
    if not isinstance(summary, dict) or summary.get("acquisition_config_sha256") != digest:
        raise ValueError("pipeline_summary.json does not match the exact acquisition YAML checksum")
    if summary.get("holography_mode") != mode or _geometry(summary.get("optics")) != grid:
        raise ValueError("Optics or camera mode in pipeline_summary.json disagree with the acquisition")
    scaling = summary.get("phase_scaling")
    if scaling is not None:
        if not isinstance(scaling, dict):
            raise ValueError("Invalid phase_scaling in pipeline_summary.json")
        for name, expected in [("model_spacing_um", spacing), ("depth_span_um", span)]:
            actual = optical_number(scaling.get(name), name, positive=True)
            if not math.isclose(actual, expected, rel_tol=1e-10):
                raise ValueError(f"phase_scaling.{name} disagrees with the optical grid")
    return dict(
        pipeline_summary_sha256=hashlib.sha256(raw).hexdigest(), phase_scaling_recorded=scaling is not None
    )


def inspect_optics(
    acquisition,
    *,
    event_origin_um,
    depth_min_um=None,
    depth_max_um=None,
    require_coverage=False,
    particles=None,
    output=None,
):
    """Calculate axial support and any whole-plane extension needed for a requested interval."""
    if output is not None and Path(output).exists():
        raise FileExistsError("Choose a new JSON path for the optics report")
    raw = Path(acquisition).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    config = _acquisition(raw)
    mode, optics = config["mode"], config["optics"]
    grid = _geometry(optics)
    separation = optics.get("phase_retrieval_distance_um")
    if mode == "dual_phase_retrieval" or separation is not None:
        separation = optical_number(separation, "optics.phase_retrieval_distance_um", positive=True)
    frames, reconstruction = config["frames"], config.get("reconstruction", {})
    if not isinstance(reconstruction, dict):
        raise ValueError("Expected a reconstruction mapping")
    stride = reconstruction.get("minip_slice_step", 2)
    if type(stride) is not int or stride < 1:
        raise ValueError("Invalid reconstruction.minip_slice_step")
    count = grid["slice_count"]
    if count < 2:
        raise ValueError("HoloD3 phase overlap needs at least two reconstruction planes")
    origin = Decimal(str(optical_number(event_origin_um, "--event-origin-um")))
    first = Decimal(str(grid["reconstruction_start_um"]))
    step = Decimal(str(grid["slice_spacing_um"]))
    start = first - origin
    span = (count - 1) * step
    end = start + span
    pitch = grid["pixel_pitch_um"]
    width, height = grid["image_size_px"]
    # Same nominal depth unit as HoloD3 PhaseGrid at 06da6e5. Acquisition indices
    # always use slice_spacing_um, including when the two spacings differ.
    scale = pitch / 10
    spacing = 100 * (scale * scale * 0.6328 / grid["wavelength_um"])
    if not 0 < spacing < math.inf or float(end) <= float(start) or float(first + span) <= float(first):
        raise ValueError("Unrepresentable optical scale or reconstruction interval")
    projection = None
    if frames.get("minip") is None:
        intervals = (count - 1) // stride
        projection = dict(
            minip_slice_step=stride,
            planes=intervals + 1,
            spacing_um=float(stride * step),
            last_relative_um=float(start + intervals * stride * step),
        )
    target = None
    if depth_min_um is not None or depth_max_um is not None or require_coverage:
        if depth_min_um is None or depth_max_um is None:
            raise ValueError("Supply both --depth-min-um and --depth-max-um to check coverage")
        target = _target(depth_min_um, depth_max_um, start, end, step, origin)
        target["extended_slice_count"] = count + target["extra_planes_near"] + target["extra_planes_far"]
    checked = (
        None if particles is None else _check_summary(particles, digest, mode, grid, spacing, float(span))
    )
    report = dict(
        schema="ra3d.optics.v1",
        acquisition_sha256=digest,
        mode=mode,
        optics=grid,
        phase_retrieval_distance_um=separation,
        field_width_um=width * pitch,
        field_height_um=height * pitch,
        last_plane_um=float(first + span),
        event_origin_um=float(origin),
        depth_min_um=float(start),
        depth_max_um=float(end),
        scaled_model_spacing_um=spacing,
        generated_projection=projection,
        requested_interval=target,
        checked_run=checked,
    )
    try:
        json.dumps(report, allow_nan=False)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Optical settings outside the representable range") from exc
    if require_coverage and not target["covered"]:
        raise ValueError(
            f"Requested depths exceed the scan [{start}, {end}] µm. "
            f"At fixed spacing add {target['extra_planes_near']} planes before and {target['extra_planes_far']} after."
        )
    if output is not None:
        write_json(report, output)
    return report
