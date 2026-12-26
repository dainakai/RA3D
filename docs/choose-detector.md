# Choose a detector and a review budget

Start with the inputs you have. For [paper reproduction](reproduction.md), use the released image model. For new acquisitions with linked observations, start with **triplets v6**. It reads raw tracks directly, handles a new child ID and can prioritize distinct events for a human reviewer. If you also have smoothed tracks, compare the combined detectors on a labeled recording before processing the full collection.

## Which output should I review?

| Goal | Suggested run | What to check |
| --- | --- | --- |
| Review a single raw recording | [Triplets with velocity, onset and duplicate ranking](triplet-duplicates.md#run-it) | Check the observed child and predicted contact separately. A low-ranked neighbor can explain the same merger. |
| Review a fixed number of events with both track tables | [Combine the two detectors](triplets.md#combine-with-a-calibrated-run) with training ranks and `--base-weight 0.2` | Strong triplet evidence can replace the trajectory location. Keep the original positions for later audits. |
| Investigate disagreement about location | Add [`--keep-alternatives`](alternative-positions.md) to the combination | This keeps both estimates and discounts nearby repeats. Count a confirmed physical merger only once. |
| Check sensitivity to diameter noise | Repeat the run with a [proposal rescorer](triplet-rescorer.md) fitted to the same v6 model | Recheck the review cutoff. Rescoring can change the candidate set. |

For both combined runs use [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare) in the trajectory run and `--blend-velocity --onset-model models/onset` in the triplet run. Omit `--downrank-duplicates` when passing `--base-run`. Fusion has its own ranking rule. Verify the [physical units](custom-data.md#trajectory-table-and-units) and [depth origins](depth-alignment.md) for each acquisition.

## What does the extra work buy?

Each row below uses **the same 10,000 prescribed mergers** in five synthetic development recordings, with a separately fitted model omitting each recording. Each budget pools all five ranked lists and includes only complete groups of tied scores. Strict 3D matching permits two frames, 100 µm in XY and 500 µm in Z, with at most one proposal per merger and one merger per proposal.

| Detector | Proposals | Strict matches in 9,000 reviews | In 10,000 reviews | Using all proposals | Strict AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trajectory v6 with training ranks | 151,239 | 8,083 | 8,204 | 8,573 | 0.82441 |
| Triplets v6 as fitted | 26,565 | 8,973 | 9,575 | 9,699 | 0.96733 |
| Triplets with velocity and onset | 26,565 | 8,977 | 9,592 | 9,722 | 0.96980 |
| Same, with duplicate ranking | 26,565 | 8,979 | **9,620** | 9,722 | 0.97010 |
| Usual combination at 0.2 | 151,591 | 8,978 | **9,690** | 9,791 | 0.97488 |
| Keep both positions at 0.2 | 177,804 | 8,978 | **9,679** | 9,865 | 0.98088 |

At 9,000 reviews, the ranked triplets found one more merger than either combination. At 10,000, the usual combination found 70 more than the ranked triplets. Keeping both positions increased the number of reachable events, but gave up 11 matches within that budget. Average precision (AP) describes the whole ranking, so a higher AP can coexist with fewer matches at a particular cutoff.

These recordings used [updated HoloD3 measurements](tracking-results.md) with rim-corrected depth and diameter. The two combined runs used the same triplets with velocity and onset, before standalone duplicate ranking. Results depend on collision frequency and particle density. On new data, check a [negative control](performance.md#what-happened-with-no-prescribed-mergers) and a [labeled low-rate recording](particle-density.md) before transferring a score threshold. See the [numeric results](detector-comparison.json) for projected matching, input and model hashes, and the optional rescorer. [Processing times](review-speed.md) start from linked tracks and exclude hologram reconstruction.

## Reproduce the comparison

Use [trajectory folds with training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare), the [v6 training directory](triplet-delays.md#fit-and-run) and its [onset model](triplet-onset.md). Both triplet training commands need `--save-fold-models`. An inference export alone lacks the omitted fits. If you trained the triplets with the same YAML as the trajectory model, omit `--triplet-project`. Otherwise supply the exact raw-only project used for that fit. Use `--tree-device cpu` if you have no native extension.

```bash
python examples/compare_triplets.py --project runs/phase-training.yaml \
  --triplet-project runs/triplet-inputs/aligned.yaml \
  --triplets models/delayed-inputs/aligned --onset-model models/onset \
  --projection runs/rank-comparison --training-ranks --base-weight 0.2 \
  --blend-velocity --compare-duplicates --review-budget 9000 10000 \
  --tree-device native --cpu-threads 4 --output runs/compare-ordinary
```

Repeat with `--keep-alternatives` and a fresh output directory for the last row. To compare rescoring, add `--rescorer models/proposal-rescorer` fitted with `--save-fold-models` and change the output directory again.

Read `metrics` in `summary.json`. The entries `trajectory`, `unadjusted_triplets`, `triplets`, `ranked_triplets` and `combined` correspond to the first five rows above. For each method, `review_budgets.strict_3d` gives matched and unmatched reviews at both limits. The sibling `projected` results use five frames and 350 µm in XY without a depth gate.

The script replays the original predictions before attaching either supplementary model and checks that every stage omitted the recording being scored. Corrected triplets go in `triplets/`. The optional `--compare-duplicates` writes a separate `ranked-triplets/` table for each recording. It leaves the combined tables at the output root unchanged.
