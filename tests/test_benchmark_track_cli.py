"""Check that both timed models use the requested contact corrections."""

from pathlib import Path
import runpy
import sys

import pytest

from ra3d.event_projection import DepthCalibration, EventProjection


@pytest.fixture
def parse(monkeypatch):
    main = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "benchmark_tracks.py"))["main"]
    received = {}

    def capture(**kwargs):
        received.update(kwargs)
        return {"reference_over_alternative": {"wall_seconds": 1}}

    monkeypatch.setitem(main.__globals__, "benchmark", capture)

    def call(*options):
        required = (
            "benchmark --scene-id 7 --tracks input --reference a --alternative b --output report".split()
        )
        monkeypatch.setattr(sys, "argv", [*required, *options])
        main()
        return received

    return call


PLANES = ["--measurement-first-plane-um", "64900", "--event-origin-um", "74900"]


def test_triplet_velocity_comparison(parse):
    result = parse("--triplets", "--blend-velocity", *PLANES)
    assert result["triplet_calibration"] == DepthCalibration(64900, 74900)
    assert result["blend_velocity"] and "projection" not in result


@pytest.mark.parametrize("side", ["reference", "alternative"])
def test_compact_output_applies_to_the_requested_side(parse, side):
    result = parse("--triplets", f"--{side}-compact", *PLANES)
    assert result[f"{side}_compact"]
    assert result["reference_compact"] != result["alternative_compact"]


def test_different_triplet_supplements(parse):
    result = parse(
        "--triplets", "--reference-rescorer", "low", "--alternative-onset-model", "timing", *PLANES
    )
    assert result["reference_rescorer"] == Path("low") and result["alternative_onset_model"] == Path("timing")
    assert result["reference_onset_model"] is None and result["alternative_rescorer"] is None


def test_separate_triplet_ranking_options(parse):
    args = parse("--triplets", "--alternative-downrank-duplicates", *PLANES)
    assert args["alternative_downrank_duplicates"] and not args["reference_downrank_duplicates"]


@pytest.mark.parametrize("blend", [False, True])
def test_trajectory_projection_comparison(parse, blend):
    result = parse("--candidate-tracks", "raw", *PLANES, *(["--blend-xy"] if blend else []))
    assert result["projection"] == EventProjection(64900, 74900, blend)
    assert "triplet_calibration" not in result and not result["blend_velocity"]


@pytest.mark.parametrize(
    "options",
    [
        ["--triplets", "--blend-xy", *PLANES],
        ["--candidate-tracks", "raw", "--blend-velocity", *PLANES],
        ["--candidate-tracks", "raw", "--reference-downrank-duplicates", *PLANES],
        ["--candidate-tracks", "raw", *PLANES[:2]],
        ["--candidate-tracks", "raw", "--blend-xy"],
        ["--candidate-tracks", "raw", "--reference-onset-model", "timing"],
        ["--candidate-tracks", "raw", "--alternative-rescorer", "model"],
    ],
)
def test_inconsistent_corrections_rejected(parse, options):
    with pytest.raises(SystemExit) as exc:
        parse(*options)
    assert exc.value.code == 2
