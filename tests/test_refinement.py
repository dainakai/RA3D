"""Separate the broad gate for fitting event centers from the final matching protocol."""

import numpy as np
import pandas as pd
import pytest

from ra3d.refinement import COORDINATES, refine_events, refinement_rows
from ra3d.rerank import event_targets


def samples():
    proposals = pd.DataFrame(
        [[5, 120.0, 50.0, 20.0], [14, 140.0, 55.0, 27.0], [15, 200.0, 60.0, 25.0], [60, 2000.0, 100.0, 33.0]],
        columns=COORDINATES,
        index=[50, 44, 55, 22],
    )
    proposals["score"] = [0.7, 0.8, 0.9, 0.6]
    proposals["base_score"] = [0.6, 0.25, 1.0, 0.49]
    proposals["candidate_id"] = ["first", "second", "third", "fourth"]
    truth = pd.DataFrame(
        dict(frame=[22, 61], x_um=[150.0, 2100.0], y_um=[50.0, 110.0], z_um=[20.0, 37.0]), index=[12, 44]
    )
    return proposals, pd.DataFrame({"variable": range(4)}), truth


def test_refinement_gate_targets_and_weights_do_not_relax_event_scoring():
    proposals, features, truth = samples()
    x, delta, weight = refinement_rows(proposals, features, truth)
    assert x.variable.tolist() == [1, 2, 3]
    np.testing.assert_allclose(delta, [[8, 10, -5, -7], [7, -50, -10, -5], [1, 100, 10, 4]])
    np.testing.assert_allclose(weight, [0.5, 1.0, 1.5])
    assert event_targets(proposals, truth).tolist() == [0, 0, 0, 1]
    with pytest.raises(ValueError, match="No training events"):
        refinement_rows(proposals, features, truth.assign(z_um=10000.0))


def test_refinement_limits_changes_and_keeps_identity():
    class Offset:
        def __init__(self, value):
            self.value = value

        def predict(self, features):
            return np.full(len(features), self.value)

    proposals, features, _ = samples()
    models = {k: Offset(v) for k, v in zip(COORDINATES, [22, -999.0, 980.0, 3210.0], strict=True)}
    result = refine_events(proposals, features, models, frame_range=(3, 65))
    pd.testing.assert_frame_equal(
        proposals,
        result[proposals.columns].assign(**{k: result[k + "_before_refinement"] for k in COORDINATES}),
    )
    assert result.candidate_id.equals(proposals.candidate_id)
    assert result.candidate_frame_unclipped.tolist() == [15, 24, 25, 70]
    assert result.candidate_frame.tolist() == [15, 24, 25, 65]
    early = refine_events(
        proposals, features, {**models, "candidate_frame": Offset(-12)}, frame_range=(3, 65)
    )
    assert early.candidate_frame_unclipped.iloc[0] == -5 and early.candidate_frame.iloc[0] == 3
    np.testing.assert_allclose(result[COORDINATES].iloc[0], [15, -780, 950, 3020])
    with pytest.raises(ValueError, match="already"):
        refine_events(result, features, models, frame_range=(3, 65))
    with pytest.raises(ValueError, match="Invalid"):
        refine_events(proposals, features, {**models, "x_um": Offset(np.nan)}, frame_range=(3, 65))
