"""Build comparable raw-track training projects from the three-way HoloD3 development audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

import pandas as pd
import yaml

from audit_tracking import assign
from ra3d.config import DEVELOPMENT_SEEDS, Units
from ra3d.io import sha256, write_json, write_table
from ra3d.tracks import read_tracks

FIRST = {"published": 64900.0, "control": 64900.0, "aligned": 74900.0}
KEYS = {"published": "frozen", "control": "control", "aligned": "phase"}


def check_audit(meta, scene):
    expected = dict(
        seed=scene,
        first_frame=0,
        stop_frame_exclusive=6000,
        truth_observations=1200000,
        xy_gate_px=8.0,
        generated_volume_front_um=74900.0,
        pixel_pitch_um=10.0,
        slice_spacing_um=100.0,
        slice_count=1024,
        reconstruction_first_um={KEYS[k]: v for k, v in FIRST.items()},
        depth_source="rim_z_um",
        diameter_source="rim_diameter_um",
        depth_repair="split",
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(
            f"Expected a complete three-way development audit with calibrated inputs for {scene}"
        )


def match_observations(tracks, particles):
    """Use the same XY-only assignment for every camera range, including the published tracks."""
    rows = tracks.sort_values(["frame", "x", "y", "z", "diameter_px"], kind="stable").reset_index(drop=True)
    truth = particles.sort_values(["frame", "particle_id"]).reset_index(drop=True)
    match, _ = assign(truth, rows, 0, 6000, 8.0)
    hit = match >= 0
    return pd.DataFrame(
        dict(
            frame=truth.frame.to_numpy()[hit],
            observed_track_id=rows.track_id.to_numpy()[match[hit]],
            source_particle_id=truth.particle_id.to_numpy()[hit],
        )
    )


def prepare(data, control, aligned, audits, output):
    projects = {key: [] for key in FIRST}
    reports = {}
    output.mkdir(parents=True, exist_ok=False)
    for scene in DEVELOPMENT_SEEDS:
        suffix = f"train/seed{scene}"
        audit = audits / str(scene) / "tracking.json"
        meta = json.loads(audit.read_text())
        check_audit(meta, scene)
        labels = data / "labels" / suffix
        src = labels / "particles.parquet"
        truth = labels / "collision_events.parquet"
        if sha256(src) != meta["truth_sha256"]:
            raise ValueError(f"Particle truth changed for {scene}")
        particles = pd.read_parquet(
            src,
            filters=[("frame", ">=", 0), ("frame", "<", 6000), ("center_in_volume", "=", 1)],
            columns=["frame", "particle_id", "x_px", "y_px"],
        )
        if len(particles) != 1200000 or not particles.groupby("frame").size().eq(200).all():
            raise ValueError(f"Incomplete particle truth for {scene}")
        files = dict(
            published=data / "tracking" / suffix / "trajectory3d.parquet",
            control=control / str(scene) / "link" / "trajectory3d.parquet",
            aligned=aligned / str(scene) / "link" / "trajectory3d.parquet",
        )
        reports[scene] = dict(audit_sha256=sha256(audit), truth_sha256=sha256(truth), methods={})
        for method, path in files.items():
            name = KEYS[method]
            digest = sha256(path)
            if digest != meta["trajectory_sha256"][name]:
                raise ValueError(f"Changed {method} input for {scene}")
            rows = read_tracks(path)
            if not rows.frame.between(0, 5999).all():
                raise ValueError("Unexpected frames outside the audited interval")
            mapping = match_observations(rows, particles)
            if len(mapping) != meta["methods"][name]["all_matched"]["n"]:
                raise ValueError("Observation count differs from the three-way audit")
            mapped = write_table(mapping, output / method / f"{scene}.parquet")
            reports[scene]["methods"][method] = dict(
                raw_sha256=digest, mapping_sha256=sha256(mapped), observations=len(rows), mapped=len(mapping)
            )
            projects[method].append(
                dict(
                    id=scene,
                    split="train",
                    exhaustive_truth=True,
                    tracks=os.path.relpath(path, output),
                    truth=os.path.relpath(truth, output),
                    mapping=os.path.relpath(mapped, output),
                    units=vars(Units()),
                )
            )
            print(scene, method, len(rows), len(mapping), flush=True)
    for name, scenes in projects.items():
        (output / f"{name}.yaml").write_text(
            yaml.safe_dump(dict(schema_version=1, scenes=scenes), sort_keys=False)
        )
    write_json(dict(first_plane_um=FIRST, event_origin_um=74900.0, scenes=reports), output / "inputs.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "control", "aligned", "audits", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
