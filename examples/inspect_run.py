"""Trace predictions from a completed 3D 'ra3d infer' run to their raw feature rows."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ra3d.config import KEY_COLUMNS

EVIDENCE = ["pre_kin_both_count", "rendered_pre_frames", "skipped_pre_frames", "pre_same_interp_count"]


def inspect_run(root: Path) -> tuple[dict, pd.DataFrame]:
    run = json.loads((root / "run.json").read_text())
    predictions = pd.read_parquet(root / "predictions.parquet")
    wide = pq.read_metadata(root / "wide.parquet").num_rows
    counts = {"scene": run["scene_id"], "wide": wide, "proposals": len(predictions)}
    if len(predictions) != run["rows"]:
        raise ValueError("Prediction count differs from run.json")
    if not wide:
        if not predictions.empty:
            raise ValueError("Predictions have no source candidates")
        return counts, predictions

    full = pd.read_parquet(root / "paper92.parquet", columns=[*KEY_COLUMNS, "image_enriched", *EVIDENCE])
    if not full.image_enriched.isin([0, 1]).all():
        raise ValueError("Expected an image budget flag of 0 or 1 on each candidate")
    acquired = full.loc[full.image_enriched.eq(1)]
    crops = acquired[["rendered_pre_frames", "skipped_pre_frames"]]
    if not crops.isin(range(10)).all().all() or not crops.sum(axis=1).eq(9).all():
        raise ValueError("Each acquired image window must account for nine frames")
    counts.update(
        static=pq.read_metadata(root / "static77.parquet").num_rows,
        image_candidates=len(acquired),
        rendered_crops=int(acquired.rendered_pre_frames.sum()),
        skipped_crops=int(acquired.skipped_pre_frames.sum()),
        scored=len(full),
    )

    # Correction may move a proposal to a different frame. Join on the original key.
    raw_keys = [*KEY_COLUMNS[:2], "candidate_frame_raw"]
    traced = predictions.merge(
        full.rename(columns={"candidate_frame": "candidate_frame_raw", "image_enriched": "source_image"}),
        on=raw_keys,
        how="left",
        validate="one_to_one",
    )
    if not traced.source_image.eq(traced.image_enriched).fillna(False).all():
        raise ValueError("A prediction is missing its raw candidate or its image flag differs")
    scores = ["paper_score", "score"] if "paper_score" in traced else ["score"]
    columns = ["review_rank", "candidate_id", "candidate_frame", *scores, "image_enriched", *EVIDENCE]
    return counts, traced.sort_values("review_rank")[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--top", type=int, default=5, help="Number of proposals to show")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        counts, rows = inspect_run(args.run)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(counts))
    if not rows.empty:
        print(rows.head(args.top).to_string(index=False, na_rep="–"))


if __name__ == "__main__":
    main()
