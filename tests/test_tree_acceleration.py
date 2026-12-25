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


def test_tree_device_is_opt_in_for_all_four_commands():
    assert tree_accelerator("cpu") is None
    with pytest.raises(ValueError, match="tree device"):
        tree_accelerator("cuda:-1")
    for command, source in [
        ("infer", "--tracks"),
        ("predict", "--features"),
        ("infer-tracks", "--tracks"),
        ("infer-triplets", "--tracks"),
    ]:
        args = [command, source, "data", "--model", "model", "--output", "out"]
        if command == "infer-triplets":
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
