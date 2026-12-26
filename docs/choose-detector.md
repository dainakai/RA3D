# Choose a detector and a review budget

If you changed the sensor, reconstruction grid or depth reference, [start with physical coordinates](physical-tracks.md). Use the same normalized observations in both detectors.

Start with the inputs you have. For [paper reproduction](reproduction.md), use the released image model. For new acquisitions with linked observations, start with **triplets v6**. It reads raw tracks directly, handles a new child ID and can prioritize distinct events for a human reviewer. If you have both v6 detectors, [try the combination on a labeled recording](combined.md) before processing the full collection.

The [five evaluation recordings](validation-results.md) show how the review limits and score cutoffs performed after model selection. In particular, on a new high-rate recording, adding the trajectory model gained 20 matches and lost six in 2,000 reviews. The development comparisons below explain how the choices were made.

For a change of optics, [compare review counts at a fixed cutoff](optical-transfer.md#what-if-i-use-a-fixed-threshold). The same number of reviews can hide movement across a score cutoff.

## Which output should I review?

| Goal | Suggested run | What to check |
| --- | --- | --- |
| Review a single raw recording | [Triplets with velocity, onset and duplicate ranking](triplet-duplicates.md#run-it) | Check the observed child and predicted contact separately. A low-ranked neighbor can explain the same merger. |
| Use both v6 detectors from a single raw table | [`ra3d infer-combined`](combined.md#start-with-a-linked-recording) smooths the input and returns one review list | Automatic smoothing requires at least one trajectory with eight observations. |
| Review a fixed number of events with both track tables | [Combine the two detectors](triplets.md#combine-with-a-calibrated-run) with training ranks and `--base-weight 0.2` | Strong triplet evidence can replace the trajectory location. Keep the original positions for later audits. |
| Investigate disagreement about location | Add [`--keep-alternatives`](alternative-positions.md) to the combination | This keeps both estimates and discounts nearby repeats. Count a confirmed physical merger only once. |
| Check sensitivity to diameter noise | Repeat the run with a [proposal rescorer](triplet-rescorer.md) fitted to the same v6 model | Recheck the review cutoff. Rescoring can change the candidate set. |

When combining in separate steps, use [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare) in the trajectory run and `--blend-velocity --onset-model models/onset` in the triplet run. Omit `--downrank-duplicates` when passing `--base-run`. Fusion has its own ranking rule. The single command applies these settings for you. Verify the [physical units](custom-data.md#trajectory-table-and-units) and [depth origins](depth-alignment.md) for each acquisition.

Before examining the annotations for a new recording, [fix the detector, review budget and cutoff](validation-protocol.md). The protocol gives separate examples for reprocessing the historical terminal recording and checking transfer to a new simulation.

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

Already have a HoloD3 detection table? [Compare its refined and rim-corrected columns](tracking-results.md#how-do-correction-and-splitting-affect-ranked-triplets) before repeating reconstruction. With splitting enabled, rim correction added 51 strict matches in 10,000 reviews for the standalone ranked triplets.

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

## Which mergers did the new model find?

With a limit of **100 reviews**, the ranked triplet detector found 92 of 100 mergers in one [synthetic development recording](rare-collisions.md). The trajectory detector found 75. The difference of 17 hides two changes. Triplets recovered **18** mergers the trajectory detector missed and **lost one** it had found. At fixed cutoffs the counts changed again.

| Selection | Detector | Reviews | Strict matches | Unmatched reviews | Missed mergers | Gained vs. trajectory | Lost vs. trajectory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed cutoff | Trajectory | 96 | 75 | 21 | 25 | — | — |
| Fixed cutoff | Triplets | 87 | 87 | 0 | 13 | 17 | 5 |
| Up to 90 reviews | Trajectory | 90 | 74 | 16 | 26 | — | — |
| Up to 90 reviews | Triplets | 90 | 89 | 1 | 11 | 18 | 3 |
| Up to 100 reviews | Trajectory | 100 | 75 | 25 | 25 | — | — |
| Up to 100 reviews | Triplets | 100 | 92 | 8 | 8 | 18 | 1 |

This example uses recording 260748 with 6,000 frames and a nominal 200 particles per frame. Both models used the updated HoloD3 measurements. Trajectory v6 used training ranks and XY projection. Triplets v6 used velocity correction, onset adjustment and duplicate ranking. We chose the cutoff for each of these specific rankings at 90% **projected** recall on the five omitted-recording folds. The table reports **strict 3D** matches on the separate development control. The [full results](paired-detectors.json) include both protocols and input checksums. One recording cannot establish a false-positive rate for another experiment.

Run [compare_detectors.py](../examples/compare_detectors.py) on the two saved prediction tables and exhaustive event truth for the same recording. Use your own paths and development cutoffs. The first run is the reference for every other run.

```bash
python examples/compare_detectors.py --scene-id 260748 --frames 6000 \
  --truth runs/260748/labels/collision_events.csv \
  --run trajectory runs/260748/trajectory/predictions.parquet 0.6106137739514526 \
  --run triplets runs/260748/ranked/predictions.parquet 0.9368062466790762 \
  --review-budget 90 100 --localization --output runs/260748/paired
```

Supply the full recording length, including empty frames. Set `--first-frame` if numbering starts at a value other than zero. Predictions need `candidate_frame`, `score` and `x_um`, `y_um`, `z_um`. The truth table needs the same three coordinates, `frame` and a unique `collision_event_id`. All estimates must share the same time and depth origins.

The paper model can extrapolate the contact just outside the recording. For labeled recordings the script verifies that the corresponding observation in `candidate_frame_raw` or the released `identity_candidate_frame` lies inside the recording. It keeps the original estimate for matching and counts such rows in `extrapolated_contacts`. Negative controls require all reported frames inside the declared exposure.

* `points.csv` gives the number of reviews, matches, misses and unmatched proposals for each protocol and selection. The rate divides all selected reviews by the full recording length in thousands of frames.
* `events.parquet` has one row per annotated event, method and selection. For example, filter to `method == "triplets"`, `selection == "budget_100"` and `strict_delta == -1` to locate the lost merger. A value of +1 identifies a gain. Zero means both methods agreed about whether the event was found. Two nearby events can exchange partners when the assignment changes. Inspect those cases before interpreting an identity change.
* `summary.json` records input hashes, gates, cutoffs, AP, maximum recall and review budgets. Scores equal to the cutoff qualify. A review limit never splits tied scores.

For a [verified recording without mergers](performance.md#measure-false-positives-on-a-recording-without-mergers), pass `--negative-control` and omit `--review-budget` and `--localization`. Use empty truth with a `frame` header. The script reports the false review load at the specified cutoffs and skips the event table, recall and AP. A recording with unknown labels cannot serve as a negative control.

## Compare two reconstruction ranges

Use the same labeled motion for both runs. Express the labels and both sets of predictions relative to the same physical origin. The example uses a 6,000-frame label file and predictions from its first 2,048 frames. The full reconstruction spans 0–102,300 µm and the shorter one spans 20,000–82,300 µm. Both runs have 32 frames of context on either side of the scored interval.

```bash
python examples/compare_detectors.py --scene-id 260740 --frames 6000 \
  --truth labels/train/seed260740/collision_events.parquet \
  --run full runs/full/combined/predictions.parquet 0.5 \
  --run short runs/short/combined/predictions.parquet 0.5 \
  --score-frames 32 2016 --review-budget 444 --common-depth-um 20000 82300 \
  --output runs/paired-depth
```

The two options act at different steps.

1. **Select the time interval before ranking.** `--score-frames 32 2016` includes truth frames and estimated contact frames 32 through 2015. The review rate uses the 1,984 scored frames. Input checks still cover the full recording. Supply predictions for every scored frame. The program cannot distinguish a missing interval from an interval with no candidates.
2. **Split the matched events by labeled depth.** `--common-depth-um 20000 82300` includes both endpoints. Each detector spends its budget once across the full volume. Matching is one-to-one across that volume. A prediction near a boundary can match a contact just beyond it. The contact's true depth determines its group.

In `depth.csv`, choose `selection=budget_444` and `protocol=strict` for the equal-effort 3D comparison. The example cutoff of 0.5 only affects the separate `fixed` rows. Add `inside` and `outside` to recover the overall counts. The `front` and `back` rows split `outside` at the two boundaries. Recall is blank for an empty group. The columns `shared`, `gained` and `lost` count truth events relative to the first run. Inspect `truth_z_um` and `inside_common_depth` in `events.parquet` for the individual contacts. Unmatched predictions have no truth depth, so use `points.csv` for the total review load and precision.

## How close were the estimated contacts?

At 100 reviews per model in the example above, the trajectory detector matched 85 of the 100 annotated mergers in projected XY. Ranked triplets matched 93. **The two sets overlapped on 82 mergers.** Restricting the error comparison to those 82 removes differences in which contacts were detected.

| Detector on the 82 shared events | Mean absolute time error (frames) | Median XY distance (µm) | Median absolute Z error (µm) | 95th percentile absolute Z error (µm) |
| --- | ---: | ---: | ---: | ---: |
| Trajectory | 0.573 | 11.34 | 8.21 | 183.20 |
| Ranked triplets | 0.049 | 2.58 | 3.69 | 12.51 |

These are conditional errors on one synthetic development recording. The assignment allows five frames and 350 µm in XY. It ignores Z, so a large depth error remains visible. The time and XY limits exclude some of the hardest cases. Use the [match and miss counts](#which-mergers-did-the-new-model-find) alongside these errors. A nearby contact can take a different partner when the review limit changes.

The optional `--localization` flag saves two additional files.

* In `localization.json`, open `selections.budget_100.methods` for each detector's own projected matches. Open `selections.budget_100.common` to compare only the shared events. The script computes the intersection separately for each budget and for `fixed`. Empty selections have zero matches and null error summaries. [The example results](paired-detectors.json) contain both sets of summaries under `localization`.
* In `pairs.parquet`, each projected match gives the annotation ID and `prediction_row`, the zero-based position in the original prediction file. Time (`dt_frames`) and depth (`dz_um`) are prediction minus truth. The lateral distance (`xy_um`) is nonnegative. For example, the following code locates large depth errors on the shared events.

```python
import pandas as pd

pairs = pd.read_parquet("runs/260748/paired/pairs.parquet")
shared = pairs[pairs.shared_panel & pairs.selection.eq("budget_100")]
print(shared.loc[shared.dz_um.abs() > 500, ["method", "collision_event_id", "prediction_row", "dz_um"]])
```

By default the shared set includes events found by every supplied run. With several runs, use `--localization trajectory triplets` to define that set from just those two names. All runs still receive individual summaries. Check the [depth origins](depth-alignment.md) if many residuals have the same sign and magnitude.
