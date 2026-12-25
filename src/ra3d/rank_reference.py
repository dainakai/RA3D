"""Compare trajectory proposals with static scores from the model's own training folds."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import SafetensorError
from safetensors.numpy import load, save

from ._core.policy import adjusted_score
from .config import KEY_COLUMNS
from .io import write_json

_FORMAT = "ra3d.trajectory-ranks.v1"
_FILENAME = "scores.safetensors"


def _training_scores(root, config):
    from .track_model import _trajectory_training_scenes, fast_screen_mask

    if config.get("source") != "prepared":
        raise ValueError("Use a trajectory model trained with --prepared to build a rank reference")
    hashes = config["training_files"]
    metadata = (root / "prepared.json").read_bytes()
    if hashlib.sha256(metadata).hexdigest() != hashes.get("prepared.json"):
        raise ValueError("Prepared project checksum does not match the trajectory model")
    scenes = _trajectory_training_scenes(json.loads(metadata))
    if list(scenes) != config["training_scenes"]:
        raise ValueError("Training scenes do not match the trajectory model")
    columns = ["synth_seed", "static_score"]
    if config.get("fast_screen"):
        columns.extend([*KEY_COLUMNS, "stage1_score"])
    for scene in scenes:
        relative = f"train/scene{scene}/static_scored.parquet"
        with (root / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes.get(relative):
                raise ValueError(f"Static score checksum mismatch for training scene {scene}")
            stream.seek(0)
            table = pd.read_parquet(stream, columns=columns)
        if table.empty or not table.synth_seed.eq(scene).fillna(False).all():
            raise ValueError(f"Missing or incorrect training scene ID for rank reference in {scene}")
        values = table.static_score.to_numpy(float)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"Invalid static probabilities in training scene {scene}")
        if config.get("fast_screen"):
            values = values[fast_screen_mask(table)]
            if config["candidate_counts"][str(scene)] != {"shortlist": len(table), "static": len(values)}:
                raise ValueError(f"Screened candidate counts do not match training scene {scene}")
        yield scene, values


def build_rank_reference(model, prepared, output):
    """Save the pooled empirical distribution without reading a validation recording."""
    from .track_model import TrackDetector

    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty output directory for the rank reference")
    detector = TrackDetector(model)
    per_scene = dict(_training_scores(Path(prepared), detector.config))
    scores = np.concatenate(list(per_scene.values()))
    scores.sort()
    payload = save({"scores": scores})
    manifest = dict(
        format=_FORMAT,
        model_sha256=detector.model_sha256,
        scores_sha256=hashlib.sha256(payload).hexdigest(),
        rows_by_scene={str(scene): len(values) for scene, values in per_scene.items()},
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / _FILENAME).write_bytes(payload)
    write_json(manifest, output / "rank.json")
    return dict(**manifest, output=str(output), rows=len(scores), bytes=len(payload))


@dataclass(frozen=True)
class RankReference:
    """A checked, read-only reference for one fitted model or its numeric export."""

    scores: np.ndarray
    manifest: dict

    @classmethod
    def read(cls, directory, model_sha256, config):
        directory = Path(directory)
        manifest = json.loads((directory / "rank.json").read_bytes())
        payload = (directory / _FILENAME).read_bytes()
        if (
            config.get("source") != "prepared"
            or not isinstance(manifest, dict)
            or manifest.get("format") != _FORMAT
            or manifest.get("model_sha256") != model_sha256
            or manifest.get("scores_sha256") != hashlib.sha256(payload).hexdigest()
        ):
            raise ValueError("Rank reference format, trajectory model or checksum mismatch")
        counts = manifest.get("rows_by_scene")
        if (
            not isinstance(counts, dict)
            or not counts
            or set(counts) != set(map(str, config["training_scenes"]))
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or (
                config.get("fast_screen")
                and any(config["candidate_counts"][s]["static"] != n for s, n in counts.items())
            )
        ):
            raise ValueError("Rank reference training scenes or row counts do not match")
        try:
            tensors = load(payload)
        except SafetensorError as exc:
            raise ValueError("Invalid rank reference payload") from exc
        scores = tensors.get("scores")
        if (
            set(tensors) != {"scores"}
            or scores.dtype != np.float64
            or scores.shape != (sum(counts.values()),)
            or not np.isfinite(scores).all()
            or scores[0] < 0
            or scores[-1] > 1
            or (scores[1:] < scores[:-1]).any()
        ):
            raise ValueError("Expected sorted, finite rank reference probabilities")
        scores.flags.writeable = False
        return cls(scores, manifest)

    def audit(self):
        return dict(self.manifest, rows_by_scene=dict(self.manifest["rows_by_scene"]))

    def percentile(self, values):
        """Use midpoints for ties and half an observation of smoothing at each tail."""
        left = self.scores.searchsorted(values, "left")
        right = self.scores.searchsorted(values, "right")
        return (left + right + 1) / (2 * (len(self.scores) + 1))

    def rescore(self, proposals, policy):
        """Keep all temporal representatives in place, then update the motion model inputs."""
        rank = self.percentile(proposals.base_score.to_numpy(float))
        score = adjusted_score(
            rank, proposals._lineage_rank.to_numpy(float), float(policy["lineage_log_odds_penalty"])
        )
        return proposals.assign(_policy_score=rank, score=score, uncorrected_score=score)
