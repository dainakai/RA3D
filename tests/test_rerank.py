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


def context_example():
    tracks, p, truth = example()
    p = p.assign(
        identity_candidate_frame=p.candidate_frame_raw, vanished_end_frame=23, _source_index=[1, 2, 0]
    )
    source = p.assign(candidate_frame=p.candidate_frame_raw, image_enriched=[1, 0, 1]).sort_values(
        "_source_index"
    )
    return tracks, p, truth.assign(z_um=490.0), source, np.array([0.35, 0.8, 0.55])


def test_source_join_rejects_mismatched_order_invalid_scores_and_negative_indices():
    from ra3d.rerank import released_proposals

    _, p, _, source, base = context_example()
    q = released_proposals(p, source, base, 0)
    assert q.base_score.tolist() == [0.8, 0.55, 0.35]
    assert q.candidate_frame_raw.tolist() == [20, 19, 22]
    assert q.x_um_raw.tolist() == p.x_um.tolist()
    assert "base_score" not in p
    with pytest.raises(ValueError, match="mismatch"):
        released_proposals(p, source.iloc[::-1], base, 0)
    with pytest.raises(ValueError, match="outside"):
        released_proposals(p.assign(_source_index=[1, 2, -1]), source, base, 0)
    with pytest.raises(ValueError, match="duplicate"):
        released_proposals(p.assign(_source_index=[1, 2, 2]), source, base, 0)
    for bad in (base[:2], base + 1, base * np.nan):
        with pytest.raises(ValueError, match="probability"):
            released_proposals(p, source, bad, 0)


def test_train_image_context_cli_and_refine_original_event_ids(tmp_path):
    from ra3d.rerank import released_proposals
    from ra3d.workflow import infer
    from ra3d.event_projection import EventProjection
    from ra3d.config import Units

    tracks, p, truth, source, base = context_example()
    (tmp_path / "scores").mkdir()
    for seed in DEVELOPMENT_SEEDS:
        for path, table in [
            (
                f"predictions/3d/train/seed{seed}.parquet",
                p.rename(columns={"score": "relation_attention_3d"}).assign(synth_seed=seed),
            ),
            (f"tracking/train/seed{seed}/smoothedtrajs.parquet", tracks),
            (f"tracking/train/seed{seed}/trajectory3d.parquet", tracks),
            (f"labels/train/seed{seed}/collision_events.parquet", truth),
            (f"features/train/seed{seed}/paper92.parquet", source),
        ]:
            file = tmp_path / path
            file.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(file, index=False)
        np.save(tmp_path / f"scores/outer_seed{seed}.npy", base)

    out = tmp_path / "model"
    assert (
        main(
            [
                "train-reranker",
                "--paper-root",
                str(tmp_path),
                "--event-context",
                "--validate",
                "--cpu-threads",
                "1",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    metadata = out / "reranker.json"
    config = json.loads(metadata.read_text())
    assert config["events"] == 15 and config["matched"] == 5
    assert config["schema"] == "ra3d.motion.v2" and len(config["features"]) == 361
    assert len(config["training_files"]) == 30
    assert not any("validation" in name for name in config["training_files"])
    assert set(config["development_conditional_on_released_proposals"]) == {"paper", "corrected", "context"}
    model = load_reranker(out)
    events = released_proposals(p, source, base, 0)
    with pytest.raises(ValueError, match="raw linked"):
        rerank(events, tracks, model)
    with pytest.raises(ValueError, match="raw linked"):
        infer("unused", "unused", tmp_path / "run", reranker=out)
    with pytest.raises(ValueError, match="frame keys"):
        rerank(events, tracks, model, candidate_tracks=tracks.iloc[::-1])
    empty = rerank(events.iloc[:0], tracks, model, candidate_tracks=tracks)
    assert empty.empty and {"x_um_before_refinement", "candidate_frame_unclipped", "paper_score"} <= set(
        empty
    )
    projection = EventProjection(74900, 74900, True)
    empty = rerank(events.iloc[:0], tracks, model, candidate_tracks=tracks, projection=projection)
    assert empty.empty and "projected_z" in empty
    with pytest.raises(ValueError, match="Raw track times"):
        rerank(events, tracks, model, candidate_tracks=tracks, projection=projection)
    aligned = events.assign(vanished_end_frame=39)
    fit = rerank(aligned, tracks, model, candidate_tracks=tracks)
    projected = rerank(aligned, tracks, model, candidate_tracks=tracks, projection=projection)
    pd.testing.assert_frame_equal(
        projected, projection.from_tracks(fit, tracks, Units()), check_like=True, check_exact=True
    )
    file, obs, updated = (tmp_path / name for name in ["p.parquet", "tracks.parquet", "out.parquet"])
    events.to_parquet(file, index=False)
    tracks.to_parquet(obs, index=False)
    assert (
        main(
            [
                "rerank",
                "--tracks",
                str(obs),
                "--candidate-tracks",
                str(obs),
                "--predictions",
                str(file),
                "--model",
                str(out),
                "--cpu-threads",
                "1",
                "--output",
                str(updated),
            ]
        )
        == 0
    )
    result = pd.read_parquet(updated)
    assert result.review_rank.tolist() == [1, 2, 3]
    original = events.set_index("candidate_id").sort_index()
    joined = result.set_index("candidate_id").sort_index()
    assert joined.index.equals(original.index)
    for c in ["candidate_frame", "x_um", "y_um", "z_um"]:
        np.testing.assert_array_equal(joined[f"{c}_before_refinement"], original[c])
        np.testing.assert_array_equal(joined[f"{c}_raw"], original[f"{c}_raw"])
    np.testing.assert_array_equal(joined.paper_score, original.score)
    assert joined.z_um.lt(original.z_um).all()
    with pytest.raises(ValueError, match="already"):
        rerank(result, tracks, model, candidate_tracks=tracks)
    timed = tmp_path / "timed"
    assert (
        main(
            [
                "train-reranker",
                "--paper-root",
                str(tmp_path),
                "--contact-timing",
                "--cpu-threads",
                "1",
                "--output",
                str(timed),
            ]
        )
        == 0
    )
    latest = load_reranker(timed)
    timing_path = timed / "reranker.json"
    timing = json.loads(timing_path.read_text())
    assert timing["schema"] == "ra3d.motion.v3" and timing["features"] == config["features"]
    assert latest["contact_timing"]
    revised = rerank(events, tracks, latest, candidate_tracks=tracks)
    assert revised.candidate_id.is_unique and set(revised.candidate_id) == set(original.index)
    timing["contact_timing"]["half_width"] = 9
    timing_path.write_text(json.dumps(timing))
    with pytest.raises(ValueError, match="contact timing"):
        load_reranker(timed)
    config["event_context"]["context_inputs"] = 60
    metadata.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="recipe"):
        load_reranker(out)
