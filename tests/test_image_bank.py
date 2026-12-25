"""A candidate key alone cannot detect incompatible geometry in a reused measurement bank."""

import numpy as np
import pandas as pd
import pytest

from ra3d.cascade import scoring_union
from ra3d.config import IMAGE_FEATURES, KEY_COLUMNS


def test_geometry_is_checked_for_selected_rows_only_and_legacy_banks_still_load():
    static = pd.DataFrame(
        dict(
            vanished_track_id=1,
            survivor_track_id=2,
            candidate_frame=np.arange(8),
            image_global_rank=np.arange(8),
            structural_vanished_rank=0,
            x_um=np.arange(8) * 10.0,
            z_um=300.0,
            vanished_diameter_um=50.0,
            survivor_diameter_um=20.0,
        )
    )
    bank = static.assign(**{c: 0.0 for c in IMAGE_FEATURES}).iloc[::-1].copy()
    baseline = scoring_union(static, bank[KEY_COLUMNS + IMAGE_FEATURES])
    assert baseline.image_enriched.sum() == 2
    bank.loc[7, "z_um"] += 10000
    pd.testing.assert_frame_equal(scoring_union(static, bank), baseline, check_exact=True)
    for key in ["x_um", "z_um", "vanished_diameter_um", "survivor_diameter_um"]:
        changed = bank.copy()
        changed.loc[1, key] += 10
        with pytest.raises(ValueError, match=key):
            scoring_union(static, changed)
    with pytest.raises(ValueError, match="does not cover"):
        scoring_union(static, bank.drop(0))
