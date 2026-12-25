"""Differential checks against the original scene-wise scoring conventions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ra3d._core.context import CONTEXT_FEATURES, context_frame
from ra3d._core.relation import build_set_arrays, event_balanced_weights, finite_context_features
from ra3d.cascade import _positive_scores, ensemble_scores
from ra3d.config import ENHANCED_FEATURES


def scene(seed):
    rng = np.random.default_rng(seed)
    lengths = [1, 3, 7, 8, 19, 20, 21, 29]
    vanished = rng.permutation(np.repeat(np.arange(len(lengths)) + 10, lengths))
    n = len(vanished)
    frame = pd.DataFrame(
        {
            "synth_seed": seed,
            "vanished_track_id": vanished,
            "survivor_track_id": 2**54 + rng.integers(0, 4, n),
            "candidate_frame": rng.permutation(n),
            "x_um": rng.normal(size=n),
            "y_um": rng.normal(size=n) * 1600,
            "z_um": rng.normal(size=n) * 30000,
            "structural_score": rng.choice([0.2, np.nan, np.inf, -np.inf], n),
            "time_offset_frame": rng.integers(-12, 13, n),
            "image_enriched": rng.integers(0, 2, n),
            "spatial_positive": rng.random(n) < 0.4,
            "matched_truth_event_id": rng.integers(0, 7, n),
        }
    )
    # Force a tie at the cutoff and a track with a missed positive.
    scores = rng.choice([0.01, 0.1, 0.5], n)
    long_group = np.flatnonzero(vanished == vanished.max())
    scores[long_group] = 0.3
    frame.loc[long_group, "spatial_positive"] = False
    frame.loc[long_group[-1], "spatial_positive"] = True
    return context_frame(frame, scores)


def relative_reference(ordered):
    coords = [ordered[key].to_numpy(np.float32) for key in ["candidate_frame", "x_um", "y_um", "z_um"]]
    ids = ordered.survivor_track_id.to_numpy()
    return np.column_stack(
        [axis - axis[0] for axis in coords]
        + [axis - axis.mean() for axis in coords]
        + [ids == ids[0], [(ids == value).mean() for value in ids]]
    ).astype(np.float32)


@pytest.mark.parametrize("top_k", [1, 8, 20, 33])
def test_set_tensors_match_stable_per_track_reference(top_k):
    contexts = [scene(7), scene(3)]
    # Source maps always contain positions, even after filtering or reindexing.
    contexts[1].index = np.arange(len(contexts[1]))[::-1] + 100
    features, mask, labels, sources, audit = build_set_arrays(contexts, top_k=top_k)
    total = positive = retained = 0
    for scene_id, context in enumerate(contexts):
        base = finite_context_features(context)
        for indices in context.groupby("vanished_track_id", sort=False).indices.values():
            selected = indices[np.argsort(-context.score.to_numpy()[indices], kind="stable")[:top_k]]
            ordered = context.iloc[selected]
            valid = mask[total]
            np.testing.assert_array_equal(valid, np.arange(top_k) < len(selected))
            np.testing.assert_array_equal(sources[total, valid, 0], scene_id)
            np.testing.assert_array_equal(sources[total, valid, 1], selected, strict=True)
            np.testing.assert_array_equal(
                labels[total, valid], ordered.spatial_positive.to_numpy(), strict=True
            )
            np.testing.assert_array_equal(
                features[total, valid, : len(CONTEXT_FEATURES)], base[selected], strict=True
            )
            np.testing.assert_array_equal(
                features[total, valid, len(CONTEXT_FEATURES) :], relative_reference(ordered), strict=True
            )
            positive += int(context.spatial_positive.iloc[indices].any())
            retained += int(ordered.spatial_positive.any())
            total += 1
    assert audit == {
        "total_groups": total,
        "output_sets": total,
        "positive_groups": positive,
        "positive_groups_with_topk_positive": retained,
        "positive_topk_coverage": retained / positive,
    }
    assert (sources[~mask] == -1).all()
    assert not labels[~mask].any()
    assert (features[~mask] == 0).all()

    weights, _ = event_balanced_weights(contexts, labels, mask, sources)
    reference = np.zeros_like(weights)
    for scene_id, context in enumerate(contexts):
        active = mask & (sources[:, :, 0] == scene_id)
        pos = active & labels
        neg = active & ~labels
        event_ids = context.matched_truth_event_id.to_numpy()[sources[:, :, 1][pos]]
        counts = np.array([np.count_nonzero(event_ids == value) for value in event_ids])
        raw = 1.0 / counts
        reference[pos] = raw / raw.sum()
        reference[neg] = 1.0 / neg.sum()
    reference /= float(reference[mask].mean())
    np.testing.assert_array_equal(weights, reference, strict=True)


def test_histogram_path_matches_raw_tree_splits_and_respects_threads(monkeypatch):
    rng = np.random.default_rng(54)
    train = pd.DataFrame(rng.normal(size=(700, 4)), columns=list("abcd"))
    train.loc[::3, "a"] = np.nan
    target = train.a.isna() | (train.b + train.c > 0.7)
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(
            max_iter=100, max_bins=32, max_leaf_nodes=5, min_samples_leaf=4, random_state=0
        ).fit(train, target)
        nodes = np.concatenate([tree.nodes for (tree,) in model._predictors])
        splits = nodes[(nodes["is_leaf"] == 0) & np.isfinite(nodes["num_threshold"])]
        probes = rng.normal(size=(3 * len(splits) + 1024, 4))
        cuts = splits["num_threshold"]
        for i, x in enumerate((np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf))):
            probes[i * len(cuts) + np.arange(len(cuts)), splits["feature_idx"]] = x
        probes[-6:] = np.array([np.nan, 0, -0.0, np.finfo(float).max, -np.finfo(float).max, 1e-313])[:, None]
        frame = pd.DataFrame(probes, columns=train.columns)
        expected = model.predict_proba(frame)[:, 1]
        model._bin_mapper.n_threads = 2
        calls = []
        predict = model._predict_iterations

        def record(*args, **kwargs):
            calls.append(kwargs.get("is_binned", False))
            return predict(*args, **kwargs)

        monkeypatch.setattr(model, "_predict_iterations", record)
        np.testing.assert_array_equal(_positive_scores(model, frame), expected, strict=True)
        assert calls == [True]
        assert model._bin_mapper.n_threads == 2
        # A stale bin mapper must fall back to the original raw split decisions.
        split = splits[0]
        model._bin_mapper.bin_thresholds_[split["feature_idx"]][split["bin_threshold"]] += 0.1
        np.testing.assert_array_equal(_positive_scores(model, frame), expected, strict=True)
        assert calls == [True, False]


def test_ensemble_keeps_public_fallback_and_feature_order():
    rng = np.random.default_rng(51)
    frame = pd.DataFrame(rng.normal(size=(1100, len(ENHANCED_FEATURES))), columns=ENHANCED_FEATURES)
    frame.loc[::3, ENHANCED_FEATURES[0]] = np.inf
    frame.loc[::7, ENHANCED_FEATURES[2]] = -np.inf

    class Probe:
        def predict_proba(self, matrix):
            assert list(matrix) == ENHANCED_FEATURES
            np.testing.assert_array_equal(
                matrix.to_numpy(), frame.replace([np.inf, -np.inf], np.nan).to_numpy()
            )
            return np.tile([0.25, 0.75], (len(matrix), 1))

    np.testing.assert_array_equal(ensemble_scores([Probe()], frame.iloc[:, ::-1]), np.full(len(frame), 0.75))


def test_rank_scatter_matches_per_set_sigmoid_with_padding_and_ties():
    import torch

    from ra3d._core.context import blend_scores
    from ra3d._core.relation import RELATION_FEATURES, relation_scores

    class PositionLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.linspace(-50, 50, 20))

        def forward(self, features, mask):
            assert torch.all(features[~mask] == 0)
            return self.logits.expand_as(mask)

    context = scene(4)
    model = PositionLogits()
    ranks, audit = relation_scores(
        context,
        model,
        np.zeros(len(RELATION_FEATURES), dtype=np.float32),
        np.ones(len(RELATION_FEATURES), dtype=np.float32),
        {"set_top_k": 20, "inference_batch_size": 3, "relation_logit_weight": 0.15},
    )
    base = context.score.to_numpy()
    learned = base.copy()
    count = 0
    for group in context.groupby("vanished_track_id", sort=False).indices.values():
        selected = group[np.argsort(-base[group], kind="stable")[:20]]
        logits = model.logits.detach().numpy()[: len(selected)]
        learned[selected] = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        count += len(selected)
    expected = blend_scores(base, learned, 0.15)
    np.testing.assert_array_equal(ranks, pd.Series(expected).rank(pct=True).to_numpy())
    assert audit["selected_rows"] == count
    assert audit["mean_absolute_probability_change"] == float(np.abs(expected - base).mean())


def test_categorical_hgb_uses_public_prediction(monkeypatch):
    rng = np.random.default_rng(123)
    x = pd.DataFrame({"a": rng.integers(0, 5, 1200), "b": rng.normal(size=1200)})
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(
            categorical_features=["a"], max_iter=100, max_leaf_nodes=3, random_state=0
        ).fit(x, x.a.isin([1, 3]) | (x.b > 1.0))
        expected = model.predict_proba(x)[:, 1]

        def fail_if_binned(*args, **kwargs):
            pytest.fail("Binned path used for categorical data")

        monkeypatch.setattr(model._bin_mapper, "transform", fail_if_binned)
        np.testing.assert_array_equal(_positive_scores(model, x), expected, strict=True)


def test_large_binned_scores_preserve_every_row_across_chunks():
    rng = np.random.default_rng(341)
    x = pd.DataFrame(rng.normal(size=(2 * 65536 + 3, 4)), columns=list("abcd"))
    x.loc[::11, "a"] = np.nan
    x.loc[[65535, 65536, 131072], "c"] = np.nan
    train = x.iloc[:1000]
    with threadpool_limits(limits=2):
        model = HistGradientBoostingClassifier(
            max_iter=100, max_bins=32, max_leaf_nodes=6, min_samples_leaf=5, random_state=1
        ).fit(train, train.a.isna() | (train.c - train.b > 0.9))
        np.testing.assert_array_equal(_positive_scores(model, x), model.predict_proba(x)[:, 1], strict=True)
