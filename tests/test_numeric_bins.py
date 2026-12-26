"""The portable scoring path must preserve every split of an exported model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ra3d import numeric_trees
from ra3d.numeric_trees import NumericForest, _encode


def stumps(cuts, *, width=2, constant=False):
    """Use one feature for every split, with alternating missing-value routes."""
    count = len(cuts)
    leaves = np.arange(1, count + 1, dtype=float) / (count * 10)
    tensors = {
        "x.baseline": np.array([-0.125]),
        "x.feature": np.tile([1, -1, -1], (count, 1)).astype(np.int16),
        "x.value": np.column_stack([cuts, -leaves, leaves]),
        "x.left": np.tile([1, 0, 0], (count, 1)).astype(np.uint8),
        "x.right": np.tile([2, 0, 0], (count, 1)).astype(np.uint8),
        "x.missing_go_to_left": np.zeros((count, 3), dtype=np.uint8),
    }
    tensors["x.missing_go_to_left"][::2, 0] = 1
    if constant:
        tensors["x.feature"][:, 0] = -1
        tensors["x.left"][:, 0] = 0
        tensors["x.right"][:, 0] = 0
    columns = ["unused", "value"] + [f"extra{i}" for i in range(width - 2)]
    return NumericForest(tensors, "x", columns, dict(max_iter=count, max_leaf_nodes=2))


@pytest.mark.parametrize("count", [254, 255, 256])
def test_exact_cuts_and_missing_bin_never_overlap(count):
    cuts = np.linspace(-5.0, 5.0, count)
    model = stumps(cuts)
    probes = np.r_[cuts, np.nextafter(cuts, -np.inf), np.nextafter(cuts, np.inf), np.nan, np.inf, -np.inf]
    table = pd.DataFrame({"unused": np.nan, "value": np.resize(probes, 32769)})
    original = [tree.nodes.copy() for (tree,) in model._predictors]
    with threadpool_limits(1):
        reference = model.predict(table)
        assert "_bins" not in vars(model)
        result = model.decision_function(table)
        assert "_bins" in vars(model)
        assert (model._bins is None) == (count > 254)
        np.testing.assert_array_equal(result, reference, strict=True)
        for old, (tree,) in zip(original, model._predictors, strict=True):
            np.testing.assert_array_equal(old, tree.nodes)


def test_duplicate_splits_signed_zero_and_infinite_threshold():
    cuts = np.tile([-0.0, 0.0, 1.0, np.inf], 32)
    model = stumps(cuts)
    tiny = np.nextafter(0.0, 1.0)
    values = np.resize([np.nan, -np.inf, -tiny, -0.0, 0.0, tiny, 1, 2, np.inf], 32768)
    table = pd.DataFrame(dict(unused=0.0, value=values))
    expected = np.full(len(table), -0.125)
    for i, cut in enumerate(cuts):
        left = np.where(np.isnan(values), i % 2 == 0, values <= cut)
        expected += np.where(left, -1, 1) * ((i + 1) / (len(cuts) * 10))
    with threadpool_limits(2):
        np.testing.assert_array_equal(model.decision_function(table), expected)
    thresholds, _ = model._bins
    assert thresholds[0].size == 0
    np.testing.assert_array_equal(thresholds[1], [0.0, 1.0, np.inf])


@pytest.mark.parametrize("dtype,threads", [(np.float32, 1), (np.float64, 3)])
def test_numeric_bins_match_sklearn_across_partial_blocks_and_cached_calls(monkeypatch, dtype, threads):
    rng = np.random.default_rng(7101)
    x = rng.normal(size=(32769, 6)).astype(dtype)
    x[::7, 1] = np.nan
    x[:, 5] = 0
    x.setflags(write=False)
    table = pd.DataFrame(x, columns=list("abcdef"), copy=False)
    monkeypatch.setattr(numeric_trees, "_BIN_BUFFER_BYTES", 8192 * x.shape[1])
    with threadpool_limits(threads):
        original = HistGradientBoostingClassifier(
            max_iter=130, max_leaf_nodes=11, early_stopping=False, random_state=1
        ).fit(table.iloc[:1200], (table.a + table.b.fillna(2) > table.c).iloc[:1200])
        tensors = {}
        _encode(tensors, "test", original)
        model = NumericForest(tensors, "test", list(table), original.get_params())
        short = table.iloc[:32767]
        np.testing.assert_array_equal(model.decision_function(short), original.decision_function(short))
        assert "_bins" not in vars(model)
        np.testing.assert_array_equal(model.decision_function(table), original.decision_function(table))
        assert model._bins is not None
        cached = model._bins
        np.testing.assert_array_equal(model.predict_proba(table), original.predict_proba(table), strict=True)
        assert cached is model._bins and not x.flags.writeable
        with pytest.raises(ValueError, match="feature names"):
            model.predict_proba(table[table.columns[::-1]])


def test_short_forest_and_other_sklearn_versions_keep_raw_traversal(monkeypatch):
    table = pd.DataFrame({"unused": 0.0, "value": np.arange(32768)})
    with threadpool_limits(1):
        for trees in (127, 128):
            model = stumps(np.arange(trees))
            if trees == 128:
                monkeypatch.setattr(numeric_trees.sklearn, "__version__", "other")
            np.testing.assert_array_equal(model.decision_function(table), model.predict(table))
            assert "_bins" not in vars(model)


def test_constant_trees_and_wide_features():
    with threadpool_limits(1):
        constant = stumps(np.full(128, 0.125), constant=True)
        frame = pd.DataFrame(dict(unused=np.nan, value=np.arange(32768)))
        np.testing.assert_array_equal(constant.decision_function(frame), np.full(len(frame), 15.875))
        assert all(len(cuts) == 0 for cuts in constant._bins[0])
        wide = stumps(np.arange(128), width=129)
        data = pd.DataFrame(np.broadcast_to(np.arange(129.0), (32768, 129)), columns=wide.feature_names_in_)
        np.testing.assert_array_equal(wide.decision_function(data), wide.predict(data))
        assert "_bins" not in vars(wide)


def test_switch_between_indexed_cpu_and_native_scoring():
    pytest.importorskip("ra3d._native")
    from ra3d.tree_acceleration import tree_accelerator

    model = stumps(np.linspace(-1, 1, 150))
    frame = pd.DataFrame(dict(unused=0.0, value=np.resize([np.nan, -np.inf, 0.0, 1.0, np.inf], 32768)))
    backend = tree_accelerator("native")
    with threadpool_limits(2):
        expected = model.decision_function(frame, accelerator=backend)
        assert "_bins" not in vars(model)
        packed = model._packed
        np.testing.assert_array_equal(expected, model.decision_function(frame))
        assert model._bins is not None and model._packed is packed
        np.testing.assert_array_equal(expected, model.decision_function(frame, accelerator=backend))
    assert len(backend.audit()["classifiers"]) == 2
