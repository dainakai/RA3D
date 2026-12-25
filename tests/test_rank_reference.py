"""Checks for the optional training distribution used when event rates shift."""

import json

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import save

from ra3d._core.policy import adjusted_score
from ra3d.io import sha256, write_json, write_table
from ra3d.rank_reference import RankReference, _training_scores


def test_percentiles_preserve_ties_and_penalize_only_alternative_lineages():
    reference = RankReference(np.array([0.1, 0.2, 0.2, 0.3]), {})
    # The two equal training scores place 0.2 at the midpoint of the mass at that value.
    np.testing.assert_array_equal(
        reference.percentile([0, 0.1, 0.15, 0.2, 0.25, 0.3, 1]), [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
    )
    p = pd.DataFrame(
        {"base_score": [0.2, 0.2, 0.15], "_lineage_rank": [1, 0, 0], "score": [0.6, 0.8, 0.4]},
        index=[4, 1, 9],
    )
    q = reference.rescore(p, {"lineage_log_odds_penalty": 1.2})
    assert q.index.tolist() == [4, 1, 9] and p.score.tolist() == [0.6, 0.8, 0.4]
    expected = adjusted_score(np.array([0.5, 0.5, 0.3]), np.array([1, 0, 0]), 1.2)
    np.testing.assert_array_equal(q.score, expected)
    np.testing.assert_array_equal(q.uncorrected_score, expected)
    assert q.score.iloc[0] < q.score.iloc[1]


def training_inputs(root):
    scenes = [10, 11, 12]
    manifest = dict(trajectory_only=True, training_scenes=scenes, validation_scenes=[13], scenes={})
    hashes = {}
    for scene in scenes:
        others = [s for s in scenes if s != scene]
        manifest["scenes"][scene] = dict(
            split="train", stage1_training_scenes=others, static_training_scenes=others
        )
        filename = f"train/scene{scene}/static_scored.parquet"
        table = pd.DataFrame({"synth_seed": [scene, scene], "static_score": [0.9, 0.2]})
        hashes[filename] = sha256(write_table(table, root / filename))
    hashes["prepared.json"] = sha256(write_json(manifest, root / "prepared.json"))
    return dict(source="prepared", training_files=hashes, training_scenes=scenes)


def test_reference_without_fast_screen_uses_only_the_verified_training_folds(tmp_path):
    config = training_inputs(tmp_path)
    data = dict(_training_scores(tmp_path, config))
    assert list(data) == [10, 11, 12] and all(a.tolist() == [0.9, 0.2] for a in data.values())
    with pytest.raises(ValueError, match="trained with --prepared"):
        list(_training_scores(tmp_path, dict(config, source="release")))
    path = tmp_path / "prepared.json"
    manifest = json.loads(path.read_text())
    manifest["scenes"]["10"]["stage1_training_scenes"] = [10, 12]
    write_json(manifest, path)
    with pytest.raises(ValueError, match="project checksum"):
        list(_training_scores(tmp_path, config))
    config["training_files"]["prepared.json"] = sha256(path)
    with pytest.raises(ValueError, match="out-of-fold"):
        list(_training_scores(tmp_path, config))


@pytest.mark.parametrize(("scene", "score"), [(13, 0.1), (10, np.nan), (10, 1.1)])
def test_mismatched_static_scores_are_rejected(tmp_path, scene, score):
    config = training_inputs(tmp_path)
    rel = "train/scene10/static_scored.parquet"
    path = write_table(pd.DataFrame({"synth_seed": [scene], "static_score": [score]}), tmp_path / rel)
    with pytest.raises(ValueError, match="Static score checksum"):
        list(_training_scores(tmp_path, config))
    config["training_files"][rel] = sha256(path)
    with pytest.raises(ValueError, match="scene ID|probabilities"):
        list(_training_scores(tmp_path, config))


def test_rank_reference_rejects_bad_ids_and_damaged_or_unsorted_tensors(tmp_path):
    config = training_inputs(tmp_path)
    path = tmp_path / "scores.safetensors"
    manifest = dict(
        format="ra3d.trajectory-ranks.v1", model_sha256="id", rows_by_scene={"10": 1, "11": 1, "12": 1}
    )

    def check(payload, **fields):
        path.write_bytes(payload)
        write_json(dict(manifest, scores_sha256=sha256(path)) | fields, tmp_path / "rank.json")
        return RankReference.read(tmp_path, "id", config)

    payload = save({"scores": np.array([0.0, 0.2, 1.0])})
    assert check(payload).scores.tolist() == [0, 0.2, 1]
    with pytest.raises(ValueError, match="checksum"):
        check(payload, scores_sha256="incorrect")
    with pytest.raises(ValueError, match="training scenes"):
        check(payload, rows_by_scene={"10": 1, "11": 1, "13": 1})
    with pytest.raises(ValueError, match="payload"):
        check(b"broken")
    for bad in (
        np.array([0.2, 0.1, 0.3]),
        np.array([0.1, np.nan, 0.4]),
        np.zeros((3, 1)),
        np.zeros(3, np.float32),
        np.zeros(2),
        np.array([-0.1, 0.1, 0.4]),
        np.array([0.1, 0.2, 1.1]),
    ):
        with pytest.raises(ValueError, match="probabilities"):
            check(save({"scores": bad}))
