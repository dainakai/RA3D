"""The optional device path must preserve the CPU decision for every numeric observation."""

import sys
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ra3d.cascade import _positive_scores
from ra3d.cli import parser
from ra3d.numeric_trees import DeviceForest, native_predictions, predict_regressors
from ra3d.tree_acceleration import _TreeAccelerator, _pack, tree_accelerator
from ra3d.triplet_export import NumericForest, _encode


def data(max_bins=255):
    rng = np.random.default_rng(102)
    x = pd.DataFrame(rng.normal(size=(1200, 7)), columns=list("abcdefg"))
    x.loc[::5, "a"] = np.nan
    x.loc[::7, "c"] = np.nan
    x["d"] = np.where(x.d >= 0, 0.0, np.nan)
    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_bins=max_bins,
        max_leaf_nodes=31,
        min_samples_leaf=5,
        random_state=1,
    ).fit(x, (x.a.fillna(-2) + x.c.fillna(2) - x.b > 0.5) | x.d.isna())
    return model, x


def test_tree_device_is_opt_in_for_all_scoring_commands():
    assert tree_accelerator("cpu") is None
    with pytest.raises(ValueError, match="tree device"):
        tree_accelerator("cuda:-1")
    for command, source in [
        ("infer", "--tracks"),
        ("predict", "--features"),
        ("infer-tracks", "--tracks"),
        ("infer-triplets", "--tracks"),
        ("infer-combined", "--tracks"),
    ]:
        model_option = "--models" if command == "infer-combined" else "--model"
        args = [command, source, "data", model_option, "model", "--output", "out"]
        if command in ("infer-triplets", "infer-combined"):
            args += ["--measurement-first-plane-um", "74900", "--event-origin-um", "74900"]
        assert parser().parse_args(args).tree_device == "cpu"
        for device in ("cuda:1", "native"):
            assert parser().parse_args(args + ["--tree-device", device]).tree_device == device


def test_missing_native_extension_has_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "ra3d.native_cpu", None)
    with pytest.raises(RuntimeError, match="RA3D_BUILD_NATIVE"):
        tree_accelerator("native")


def wide_forest(width, dtype):
    # Choose splits on both sides of the 7-bit boundary and exercise both
    # missing branches on the last feature. No training needed for this fixture.
    splits = [127, 128, width - 1, width - 1]
    tensors = {
        "test.baseline": np.array([-0.125]),
        "test.value": np.array([[0.25, -(2.0**i), 2.0**i] for i in range(4)]),
        "test.feature": np.array([[f, -1, -1] for f in splits], dtype=np.int16),
        "test.left": np.array([[1, 0, 0]] * 4, dtype=np.uint8),
        "test.right": np.array([[2, 0, 0]] * 4, dtype=np.uint8),
        "test.missing_go_to_left": np.array([[i % 2, 0, 0] for i in range(4)], dtype=np.uint8),
    }
    names = [str(i) for i in range(width)]
    model = NumericForest(tensors, "test", names, {"max_iter": 4, "max_leaf_nodes": 2})
    matrix = np.zeros((2051, width), dtype=dtype)
    for i, feature in enumerate(splits[:3]):
        matrix[:, feature] = np.roll(np.resize([np.nan, 0.25, 0.5, -0.25], len(matrix)), i)
    return model, pd.DataFrame(matrix, columns=names)


@pytest.mark.parametrize("device", ["cuda:0", "native"])
def test_narrow_backend_uses_portable_prediction_for_exported_wide_trees(device):
    model, frame = wide_forest(277, np.float32)
    assert _pack(model) is None
    backend = _TreeAccelerator(device, lambda *_: pytest.fail("A narrow backend saw wide input"))
    with threadpool_limits(1):
        expected = model.predict_proba(frame)
        np.testing.assert_array_equal(model.predict_proba(frame, accelerator=backend), expected)
    assert backend.audit() == {"device": device, "classifiers": []}
    with pytest.raises(ValueError, match="Too many features"):
        backend.score_packed(model._packed, frame.to_numpy())


@pytest.mark.skipif(find_spec("ra3d._native") is None, reason="Optional CPU extension")
@pytest.mark.parametrize("width", [277, 1024])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wide_numeric_trees_preserve_missing_routes_thresholds_and_audit(width, dtype):
    model, frame = wide_forest(width, dtype)
    backend = tree_accelerator("native")
    with threadpool_limits(2):
        expected = model.predict(frame)
        np.testing.assert_array_equal(model.predict(frame, accelerator=backend), expected, strict=True)
        np.testing.assert_array_equal(
            model.predict_proba(frame, accelerator=backend), model.predict_proba(frame), strict=True
        )
        short = frame.iloc[:1023]
        np.testing.assert_array_equal(model.predict(short, accelerator=backend), expected[:1023])
    call = {"rows": len(frame), "features": width, "trees": 4}
    assert backend.audit() == {"device": "native", "classifiers": [call], "regressors": [call]}


def test_packed_split_fields_and_missing_routes_match_sklearn_on_cpu():
    with threadpool_limits(limits=1):
        model, x = data(32)
        params, cuts, values, depths, baseline = _pack(model)
        observed = x.to_numpy()
        predicted = np.full(len(x), baseline[0, 0])
        for tree, depth in enumerate(depths):
            cursor = np.zeros(len(x), dtype=np.int32)
            for _ in range(depth):
                word = params[tree, cursor]
                feature = (word >> 12) & 127
                value = observed[np.arange(len(x)), feature]
                left = np.where(
                    np.isnan(value),
                    ((word >> 19) & 1) == 1,
                    value <= cuts[tree, cursor],
                )
                cursor = np.where(left, word & 63, (word >> 6) & 63)
            predicted += values[tree, cursor]
        np.testing.assert_array_equal(model.decision_function(x), predicted, strict=True)
        model._predictors[0][0].nodes["left"][0] = 300
        assert _pack(model) is None


def test_packing_respects_each_trees_size_and_rejects_padding_edges():
    from types import SimpleNamespace

    model, _ = wide_forest(277, np.float32)
    # A three-node tree and a constant tree in the same ensemble.
    a = model._predictors[0][0].nodes.copy()
    b = a[1:].copy()[:1]
    b["depth"] = 0
    mixed = SimpleNamespace(
        n_features_in_=277,
        _predictors=[(SimpleNamespace(nodes=n),) for n in (a, b)],
        _baseline_prediction=model._baseline_prediction,
    )
    params, cuts, leaves, depth, _ = _pack(mixed, wide=True)
    np.testing.assert_array_equal(depth, [1, 0])
    for field in (params, cuts, leaves):
        assert field.flags.c_contiguous and field.shape == (2, 64)
        assert not field[0, 3:].any() and not field[1, 1:].any()
    for field, value in (
        ("left", 3),
        ("right", 63),
        ("depth", 3),
        ("missing_go_to_left", 2),
        ("is_categorical", 1),
        ("feature_idx", 277),
    ):
        old = a[field][0]
        a[field][0] = value
        assert _pack(mixed, wide=True) is None
        a[field][0] = old
    b["depth"] = 1
    assert _pack(mixed, wide=True) is None


@pytest.mark.skipif(find_spec("ra3d._native") is None, reason="Optional CPU extension")
@pytest.mark.parametrize("rows,threads", [(1, 1), (127, 4), (128, 2), (1023, 3), (1025, 1), (2051, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grouped_numeric_outputs_preserve_scores_and_audits(rows, threads, dtype):
    model, frame = wide_forest(277, dtype)
    other, _ = wide_forest(277, dtype)
    other._baseline_prediction[0, 0] = 1.75
    frame = frame.iloc[:rows]
    acc = tree_accelerator("native")
    with threadpool_limits(threads):
        expected = [m.predict(frame) for m in [model, other]]
        prob = other.predict_proba(frame)[:, 1]
        delta, scores = native_predictions(frame, [model, other], [other], acc)
    np.testing.assert_array_equal(delta, np.column_stack(expected), strict=True)
    np.testing.assert_array_equal(scores[0], prob, strict=True)
    call = dict(rows=rows, features=277, trees=4)
    assert acc.audit() == dict(device="native", classifiers=[call], regressors=[call, call])
    with pytest.raises(ValueError, match="feature names"):
        native_predictions(frame.iloc[:, ::-1], [model], [other], acc)
    assert len(acc.calls) == 1 and len(acc.regressors) == 2


def test_grouped_offset_fallback_does_not_call_a_narrow_device():
    model, frame = wide_forest(277, np.float32)
    for acc in (None, _TreeAccelerator("native", None), _TreeAccelerator("cuda:0", None)):
        assert native_predictions(frame, [model], [model], acc) is None
    assert (
        native_predictions(frame, [model, object()], [], _TreeAccelerator("native", None, max_features=1024))
        is None
    )


@pytest.mark.parametrize("rows", [0, 1, 1025])
def test_event_corrections_keep_mixed_columns_order_and_inputs(rows):
    model, frame = wide_forest(389, np.float32)
    other, _ = wide_forest(389, np.float32)
    other._baseline_prediction[0, 0] = 2.0
    frame = frame.iloc[:rows].copy()
    frame.index = frame.index[::-1]
    frame["4"] = np.arange(rows, dtype=np.int64)
    frame["128"] = frame["128"].astype(np.float64)
    original = frame.copy(deep=True)
    models = {"frame": model, "x": other}
    with threadpool_limits(1):
        actual = predict_regressors(models, reversed(models), frame)
        assert list(actual) == ["x", "frame"]
        for key, values in actual.items():
            np.testing.assert_array_equal(values, models[key].predict(frame), strict=True)
        with pytest.raises(ValueError, match="order"):
            predict_regressors(models, models, frame.iloc[:, ::-1])
    pd.testing.assert_frame_equal(original, frame, check_exact=True)


@pytest.mark.skipif(find_spec("ra3d._native") is None, reason="Optional CPU extension")
@pytest.mark.parametrize("rows", [0, 1023, 1024, 2051])
def test_native_event_corrections_share_one_call_but_keep_separate_audits(rows, monkeypatch):
    model, frame = wide_forest(389, np.float64)
    other, _ = wide_forest(389, np.float64)
    other._baseline_prediction[0, 0] = -0.75
    frame = frame.iloc[:rows]
    acc = tree_accelerator("native")
    grouped = acc.score_group
    calls = []

    def record(forests, matrix, *, regressors):
        calls.append((matrix.shape, len(forests), regressors))
        return grouped(forests, matrix, regressors=regressors)

    monkeypatch.setattr(acc, "score_group", record)
    models = {"frame": DeviceForest(model, acc), "x": DeviceForest(other, acc)}
    with threadpool_limits(3):
        result = predict_regressors(models, ["x", "frame"], frame)
        used = int(rows >= 1024)
        assert calls == [((rows, 389), 2, 2)] * used
        assert len(acc.regressors) == 2 * used and not acc.calls
        np.testing.assert_array_equal(result["frame"], model.predict(frame), strict=True)
        np.testing.assert_array_equal(result["x"], other.predict(frame), strict=True)
        with pytest.raises(ValueError, match="order"):
            predict_regressors(models, models, frame.iloc[:, ::-1])
        separate = tree_accelerator("native")
        models["x"] = DeviceForest(other, separate)
        mixed = predict_regressors(models, models, frame)
        assert len(calls) == used and len(acc.regressors) == 3 * used and len(separate.regressors) == used
        for key, values in mixed.items():
            np.testing.assert_array_equal(values, result[key], strict=True)


def test_fitted_regressors_see_original_matrix_and_older_native_builds_fall_back():
    model, matrix = wide_forest(277, np.float32)
    narrow = _TreeAccelerator("native", lambda *_: pytest.fail("Too many features"))

    class Fitted:
        def predict(self, table):
            assert table is matrix
            return np.zeros(len(table))

    with threadpool_limits(1):
        models = {"x": DeviceForest(model, narrow), "z": Fitted()}
        mixed = predict_regressors(models, models, matrix)
        single = predict_regressors(models, ["x"], matrix)
        assert not mixed["z"].any() and not narrow.regressors
        np.testing.assert_array_equal(mixed["x"], model.predict(matrix), strict=True)
        np.testing.assert_array_equal(mixed["x"], single["x"], strict=True)


@pytest.mark.parametrize("device", [pytest.param("cuda:0", marks=pytest.mark.gpu), "native"])
@pytest.mark.parametrize("max_bins", [32, 255])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scores_preserve_thresholds_missing_values_and_partial_tiles(max_bins, dtype, device):
    if device == "native":
        if find_spec("ra3d._native") is None:
            pytest.skip("Install the optional CPU extension")
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or not torch.version.cuda:
            pytest.skip("No NVIDIA CUDA device")
        pytest.importorskip("triton")
    with threadpool_limits(limits=2):
        model, x = data(max_bins)
        rng = np.random.default_rng(82)
        probes = rng.normal(size=(131072 + 317 if max_bins == 255 else 17177, x.shape[1]))
        nodes = np.concatenate([t.nodes for (t,) in model._predictors])
        splits = nodes[(nodes["is_leaf"] == 0) & np.isfinite(nodes["num_threshold"])]
        cuts = splits["num_threshold"]
        for k, v in enumerate((np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf))):
            probes[k * len(cuts) + np.arange(len(cuts)), splits["feature_idx"]] = v
        probes[-8:] = np.array(
            [
                np.nan,
                0,
                -0.0,
                np.finfo(dtype).max,
                -np.finfo(dtype).max,
                np.inf,
                -np.inf,
                np.finfo(dtype).smallest_subnormal,
            ]
        )[:, None]
        frame = pd.DataFrame(probes.astype(dtype), columns=x.columns)
        backend = tree_accelerator(device)
        expected = model.predict_proba(frame)[:, 1]
        with pytest.raises(ValueError, match="feature names"):
            _positive_scores(model, frame[frame.columns[::-1]], accelerator=backend)
        for _ in range(2):
            got = _positive_scores(model, frame, accelerator=backend)
            np.testing.assert_array_equal(expected, got, strict=True)
        saved = backend.audit()
        assert saved["device"] == device
        assert saved["classifiers"] == [{"rows": len(frame), "features": 7, "trees": 100}] * 2
        short = frame.iloc[:10]
        np.testing.assert_array_equal(
            _positive_scores(model, short, accelerator=backend), model.predict_proba(short)[:, 1]
        )
        tensors = {}
        _encode(tensors, "export", model)
        exported = NumericForest(tensors, "export", list(x), model.get_params())
        accelerated = tree_accelerator(device)
        for _ in range(2):
            got = exported.predict_proba(frame, accelerator=accelerated)[:, 1]
            np.testing.assert_array_equal(expected, got, strict=True)
        assert accelerated.audit() == saved
        first = splits[0]
        model._bin_mapper.bin_thresholds_[first["feature_idx"]][first["bin_threshold"]] += 0.01
        np.testing.assert_array_equal(_positive_scores(model, frame, accelerator=backend), expected)
        assert backend.audit() == saved
