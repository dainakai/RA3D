"""Find a second set of observations for a retained triplet without moving the event."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import require_columns, require_integer
from .triplets import LAGS, PARENT_IDS, TRIPLET_IDS, SUPPRESSION_FRAMES

_MARGIN = 0.01
_KEYS = [*TRIPLET_IDS, "parent_frame", "child_frame"]
SUGGESTED = ["suggested_" + key for key in [*_KEYS, "identity_score"]]


def _shared_parent(a, b):
    """Allow the diameter order of the same two parents to change between frames."""
    return (a[:, :, None] == b[:, None, :]).any(axis=(1, 2))


def suggest_identities(events, ranked, owners, score_identity):
    """Score only eligible later observations. Each belongs to its first suppressor."""
    winners = np.flatnonzero(owners < 0)
    rows = np.flatnonzero(owners >= 0)
    target = np.searchsorted(winners, owners[rows])
    if (
        len(owners) != len(ranked)
        or len(events) != len(winners)
        or (target >= len(winners)).any()
        or (owners[rows] >= rows).any()
        or not np.array_equal(winners[target], owners[rows])
    ):
        raise ValueError("Each suppressed proposal must have one retained owner")

    # Use the observed frame from the unsmoothed recording and the estimated
    # contact from the retained event. An alternative never sets the contact time.
    contact = events.candidate_frame.to_numpy()[target]
    observed = ranked.candidate_frame.to_numpy()[rows]
    shared = _shared_parent(ranked[PARENT_IDS].to_numpy()[rows], events[PARENT_IDS].to_numpy()[target])
    use = (
        shared
        & (ranked.parent_frame.to_numpy()[rows] < contact)
        & (observed >= contact)
        & (observed > events.child_frame.to_numpy()[target])
    )
    rows, target = rows[use], target[use]
    # The stable collision sort preserves the original motion-feature index.
    values = score_identity(ranked.index.to_numpy()[rows]) if len(rows) else np.empty(0)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid identity score for a later observation")
    peak = np.full(len(events), -np.inf)
    np.maximum.at(peak, target, values)
    better = peak > events.identity_score.to_numpy() + _MARGIN
    best = (values == peak[target]) & better[target]
    # Equal identity scores use the earlier row in stable collision order.
    selected = np.full(len(events), len(ranked), np.int64)
    np.minimum.at(selected, target[best], rows[best])
    result = events.copy()
    for key in _KEYS:
        source = "candidate_frame" if key == "child_frame" else key
        # Nullable integers keep large IDs exact, even when only one row has a suggestion.
        column = pd.array(np.zeros(len(result), dtype=np.int64), dtype="Int64")
        column[~better] = pd.NA
        column[better] = ranked[source].to_numpy()[selected[better]]
        result["suggested_" + key] = column
    result["suggested_identity_score"] = np.where(better, peak, np.nan)
    return result, dict(
        eligible_observations=len(rows),
        suggested_events=int(better.sum()),
        minimum_score_gain=_MARGIN,
        selection="later_child_shared_parent",
    )


def validate_suggestions(events):
    """Check the optional observation keys on standalone inputs before fusion or review."""
    if not any(key in events for key in SUGGESTED):
        return
    require_columns(events, [*SUGGESTED, "identity_score", "child_frame", "candidate_frame", *PARENT_IDS])
    present = events.suggested_identity_score.notna()
    if not events[SUGGESTED].notna().eq(present, axis=0).all().all():
        raise ValueError("A suggested triplet needs both frames, all three track IDs and an identity score")
    if not present.any():
        return
    part = events.loc[present]
    alternate = part[SUGGESTED].rename(columns=lambda key: key.removeprefix("suggested_"))
    require_integer(alternate, _KEYS, name="suggested observations")
    require_columns(alternate, ["identity_score"], finite=True)
    if (
        (alternate[TRIPLET_IDS] < 0).any().any()
        or alternate.small_parent_track_id.eq(alternate.large_parent_track_id).any()
        or not _shared_parent(alternate[PARENT_IDS].to_numpy(), part[PARENT_IDS].to_numpy()).all()
        or not (alternate.child_frame - alternate.parent_frame).isin(LAGS).all()
        or not (alternate.parent_frame < part.candidate_frame).all()
        or not (alternate.child_frame >= part.candidate_frame).all()
        or not (alternate.child_frame > part.child_frame).all()
        or not (alternate.child_frame - part.child_frame).between(1, SUPPRESSION_FRAMES).all()
        or not alternate.identity_score.between(0, 1).all()
        or not (alternate.identity_score > part.identity_score + _MARGIN).all()
    ):
        raise ValueError("Invalid later observation or identity score for a suggested triplet")
