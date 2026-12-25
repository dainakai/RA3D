"""Keep the documented example executable without downloading a model or holograms."""

import json
from pathlib import Path
import runpy

import pandas as pd
import pytest

from ra3d.io import write_table

inspect_run = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "inspect_run.py"))["inspect_run"]


def test_trace_uses_raw_frame_and_checks_image_windows(tmp_path):
    source = pd.DataFrame(
        {
            "vanished_track_id": [4, 4],
            "survivor_track_id": [5, 5],
            "candidate_frame": [10, 11],
            "image_enriched": [1, 0],
            "pre_kin_both_count": [3, 4],
            "rendered_pre_frames": [7, None],
            "skipped_pre_frames": [2, None],
            "pre_same_interp_count": [2, None],
        }
    )
    for name in ("wide", "static77", "paper92"):
        write_table(source, tmp_path / f"{name}.parquet")
    prediction = source.iloc[:1, :4].assign(
        candidate_frame_raw=10, candidate_frame=11, review_rank=1, candidate_id="7:4:5:10", score=0.85
    )
    write_table(prediction, tmp_path / "predictions.parquet")
    (tmp_path / "run.json").write_text(json.dumps({"scene_id": 7, "rows": 1}))
    counts, rows = inspect_run(tmp_path)
    assert counts["image_candidates"] == 1 and counts["rendered_crops"] == 7
    assert counts["scored"] == 2 and counts["proposals"] == 1
    assert rows.iloc[0].pre_kin_both_count == 3
    write_table(prediction.assign(paper_score=0.99), tmp_path / "predictions.parquet")
    _, reranked = inspect_run(tmp_path)
    assert reranked.iloc[0].paper_score == 0.99 and reranked.iloc[0].score == 0.85
    write_table(prediction.assign(candidate_frame_raw=42), tmp_path / "predictions.parquet")
    with pytest.raises(ValueError, match="raw candidate"):
        inspect_run(tmp_path)
    write_table(prediction, tmp_path / "predictions.parquet")
    source.loc[0, "skipped_pre_frames"] = 1
    write_table(source, tmp_path / "paper92.parquet")
    with pytest.raises(ValueError, match="nine frames"):
        inspect_run(tmp_path)


def test_trace_empty_inference(tmp_path):
    empty = pd.DataFrame(columns=["candidate_frame"])
    for name in ("wide", "predictions"):
        write_table(empty, tmp_path / f"{name}.parquet")
    (tmp_path / "run.json").write_text(json.dumps({"scene_id": 7, "rows": 0}))
    counts, rows = inspect_run(tmp_path)
    assert counts == {"scene": 7, "wide": 0, "proposals": 0}
    assert rows.empty
