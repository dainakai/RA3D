import json

import numpy as np
import pandas as pd
import pytest

from ra3d import __version__
from ra3d.cli import main
from ra3d.config import DEVELOPMENT_SEEDS
from ra3d.rerank import event_features, event_targets, load_reranker, rerank, train_reranker


def example():
    time = np.arange(40)
    tracks = pd.DataFrame(
        {
            "track_id": np.repeat([100001, 200004], len(time)),
            "frame": np.tile(time, 2),
            "x": np.r_[time, 40 - time],
            "y": 1.0,
            "z": 5.0,
            "diameter_px": np.r_[np.ones(40), np.where(time > 20, 2 ** (1 / 3), 1.0)],
        }
    )
    p = pd.DataFrame(
        {
            "candidate_frame": [20, 21, 22],
            "candidate_frame_raw": [20, 19, 22],
            "vanished_track_id": 100001,
            "survivor_track_id": 200004,
            "score": [0.8, 0.7, 0.1],
            "_policy_score": [0.8, 0.75, 0.5],
            "_lineage_rank": [0, 1, 2],
            "x_um": [200.0, 210.0, 1200.0],
            "y_um": 10.0,
            "z_um": 500.0,
            "candidate_id": ["a", "b", "c"],
        }
    )
    truth = pd.DataFrame({"frame": [20], "x_um": [200.0], "y_um": [10.0]})
    return tracks, p, truth


def test_extrapolation_competition_and_targets():
    tracks, p, g = example()
    x = event_features(p, tracks)
    assert x.shape == (3, 60)
    assert x.near_competitor.tolist() == [0.7, 0.8, 0.0]
    assert x.vanished_count.iloc[0] == 14 and x.post_count.iloc[0] == 14
    assert x.vanished_speed_xy.iloc[0] == 10
    assert x.parents_xy.iloc[0] == pytest.approx(0)
    assert x.diameter_residual.iloc[0] == pytest.approx(0)
    np.testing.assert_array_equal(event_targets(p, g), [1, 0, 0])
    pd.testing.assert_frame_equal(
        x, event_features(p.assign(identity_training_selected=1, matched_truth_event_id=5), tracks)
    )
    with pytest.raises(ValueError, match="single scene"):
        event_features(p.assign(synth_seed=[1, 1, 2]), tracks)
    with pytest.raises(ValueError, match="missing trajectory"):
        event_features(p, tracks[tracks.track_id == 100001])
    sparse = event_features(p.iloc[:1], tracks.loc[tracks.frame.isin([4, 35])])
    assert sparse.vanished_count.item() == 1 and np.isnan(sparse.vanished_speed_xy.item())
    assert sparse.near_competitor.item() == 0


def test_fit_separate_reranker_and_replay(tmp_path):
    tracks, p, truth = example()
    for seed in DEVELOPMENT_SEEDS:
        for path, table in [
            (
                f"predictions/3d/train/seed{seed}.parquet",
                p.rename(columns={"score": "relation_attention_3d"}).assign(synth_seed=seed),
            ),
            (f"tracking/train/seed{seed}/smoothedtrajs.parquet", tracks),
            (f"labels/train/seed{seed}/collision_events.parquet", truth),
        ]:
            file = tmp_path / path
            file.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(file, index=False)
    out = tmp_path / "rank"
    config = train_reranker(tmp_path, out, 1)
    assert config["matched"] == 5 and config["events"] == 15
    assert not any("validation" in path for path in config["training_files"])
    model = load_reranker(out)
    result = rerank(p, tracks, model)
    pd.testing.assert_frame_equal(
        p.sort_values("candidate_id").reset_index(drop=True),
        result.drop(columns=["review_rank", "score"])
        .rename(columns={"paper_score": "score"})
        .sort_values("candidate_id")[p.columns]
        .reset_index(drop=True),
    )
    assert result.review_rank.tolist() == [1, 2, 3]
    assert rerank(p.iloc[:0], tracks, model).empty
    with pytest.raises(ValueError, match="already"):
        rerank(result, tracks, model)
    with pytest.raises(FileExistsError):
        train_reranker(tmp_path, out)
    (out / "reranker.json").write_text(json.dumps({**config, "sha256": "a" * 64}))
    with pytest.raises(ValueError, match="checksum"):
        load_reranker(out)


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"RA3D {__version__}"
