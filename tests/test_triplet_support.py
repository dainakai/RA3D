"""A suggestion refers to different observations of the same proposed collision."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from ra3d.triplet_fusion import combine_triplets
from ra3d.triplet_model import _suppress
from ra3d.triplet_support import SUGGESTED, suggest_identities, validate_suggestions


def example():
    # In collision order. The first and second peaks are too far apart to
    # suppress each other. The next two observations are near both.
    big = 2**53 + 1
    ranked = pd.DataFrame(
        dict(
            candidate_frame=[10, 10, 11, 12, 11, 11, 12, 9],
            parent_frame=[7, 7, 8, 9, 8, 8, 11, 6],
            x_um=[1, 600, 300, 310, 5, 585, 6, 6],
            y_um=0.0,
            z_um=200.0,
            small_parent_track_id=[1, 1, 3, 4, 7, 1, 1, 1],
            large_parent_track_id=[2, 5, 1, 1, 8, 9, 2, 2],
            child_track_id=[11, 12, big, big + 1, 18, 20, 22, 24],
            score=np.linspace(0.95, 0.5, 8),
        ),
        index=[6, 4, 7, 2, 1, 0, 3, 5],
    )
    owners = np.full(len(ranked), -1, np.int64)
    retained = _suppress(ranked, owners=owners)
    events = retained.assign(child_frame=retained.candidate_frame, identity_score=[0.2, 0.5])
    return events, ranked, owners


def test_first_suppressor_owns_each_child_and_stable_tie_break_preserves_large_ids():
    events, ranked, owners = example()
    assert owners.tolist() == [-1, -1, 0, 0, 0, 1, 0, 0]

    def scores(rows):
        # Only later rows with a shared parent and valid time bracket.
        assert rows.tolist() == [7, 2, 0]
        return np.array([0.85, 0.85, 0.51])

    result, meta = suggest_identities(events, ranked, owners, scores)
    validate_suggestions(result)
    assert meta["suggested_events"] == 1 and meta["eligible_observations"] == 3
    assert result.suggested_child_track_id.iloc[0] == 2**53 + 1
    assert result.suggested_child_frame.iloc[0] == 11 and result.suggested_parent_frame.iloc[0] == 8
    assert result.suggested_small_parent_track_id.iloc[0] == 3
    assert result.suggested_large_parent_track_id.iloc[0] == 1
    assert result.suggested_identity_score.iloc[0] == 0.85
    assert result[SUGGESTED].iloc[1].isna().all()
    assert result.suggested_child_track_id.dtype == "Int64"
    pd.testing.assert_frame_equal(result.drop(columns=SUGGESTED), events, check_exact=True)


def test_empty_no_support_and_invalid_scores():
    events, ranked, owners = example()
    for n in (0, 2):
        result, meta = suggest_identities(events.iloc[:n], ranked.iloc[:n], owners[:n], None)
        validate_suggestions(result)
        assert not meta["suggested_events"] and result[SUGGESTED].isna().all().all()
    with pytest.raises(ValueError, match="Invalid identity score"):
        suggest_identities(events, ranked, owners, lambda ix: np.full(len(ix), np.nan))
    owners[3] = 2
    with pytest.raises(ValueError, match="retained owner"):
        suggest_identities(events, ranked, owners, None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("parent_frame", None),
        ("child_frame", 10),
        ("parent_frame", 10),
        ("large_parent_track_id", 3),
        ("large_parent_track_id", 55),
        ("child_track_id", -1),
        ("identity_score", 0.21),
        ("identity_score", 1.01),
    ],
)
def test_incomplete_or_incompatible_suggestion(field, value):
    events, ranked, owners = example()
    result, _ = suggest_identities(events, ranked, owners, lambda ix: np.array([0.7, 0.5, 0.1]))
    result.loc[0, "suggested_" + field] = value
    with pytest.raises(ValueError, match="suggested"):
        validate_suggestions(result)


@pytest.mark.parametrize("keep", [True, False])
def test_fusion_keeps_the_suggestion_with_its_evidence(keep):
    api = runpy.run_path(str(Path(__file__).with_name("test_triplet_fusion.py")))
    base, trips = api["sample"]()
    trips = trips.assign(
        child_frame=trips.candidate_frame,
        child_x_um=trips.x_um,
        child_y_um=trips.y_um,
        child_z_um=trips.z_um,
        offset_xy_weight=0.5,
        exact_frame_score=0.7,
        identity_score=0.3,
    )
    reference = combine_triplets(base, trips, keep_alternatives=keep, **api["KW"])[0]
    for key, value in zip(SUGGESTED, [1, 5, 2**53 + 3, 19, 22, 0.8], strict=True):
        trips[key] = pd.array([value] + [None] * 4, dtype="Int64" if key != SUGGESTED[-1] else "float64")
    output = combine_triplets(base, trips, keep_alternatives=keep, **api["KW"])[0]
    pd.testing.assert_frame_equal(output[list(reference)], reference, check_exact=True)
    rows = output.loc[output.suggested_identity_score.notna()]
    assert rows.candidate_id.tolist() == (["child1"] if keep else ["best"])
    assert rows.suggested_child_track_id.iloc[0] == 2**53 + 3
