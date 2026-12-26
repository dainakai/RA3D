# Review likely repeat detections later

A single merger can produce several plausible child observations. With a fixed review budget, inspecting the same merger twice can leave a different merger unseen. Add `--downrank-duplicates` to a standalone [triplet detector](triplets.md) with learned contact offsets (v4–v6) to move likely repeats lower in the queue.

On five synthetic development recordings, **9,620 of 10,000 annotated mergers** had a strict 3D match in the first 10,000 reviews, up from 9,592. We gained 31 and lost 3 matches. All 26,565 proposals remained available. This option changes the score and order only. It needs no new weights. [Measurements and prediction hashes](triplet-duplicates.json)

## Run it

Use the raw linked trajectories and the units of the recording. This example uses [updated HoloD3 and the calibrated depth origin](depth-alignment.md). It includes the optional [v6 onset model](triplet-onset.md). Omit `--onset-model models/onset` if you only have a detector with learned offsets.

```bash
ra3d inspect-triplets --model models/contact-delayed
ra3d infer-triplets --model models/contact-delayed --onset-model models/onset \
  --tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --blend-velocity --downrank-duplicates --output runs/42/ranked
```

If [RA3D linked your measurements](upstream.md#use-the-link-directory-for-collision-detection), replace `--tracks`, `--measurement-first-plane-um`, `--pixel-pitch-um` and `--slice-spacing-um` with `--link-run runs/42/link` when all three optical values are recorded. Keep `--event-origin-um`, the frame rate and the image size.

The original paper pipeline and default inference are unchanged. With a separate trajectory detector, use the [two-detector ranking](alternative-positions.md) instead. It uses a different window and handles cross-detector support. Applying both penalties to the same observations could hide genuine contacts. RA3D rejects `--downrank-duplicates` with `--base-run`.

## Inspect a pair

In recording 260740, two proposals on child track 13924 passed the initial five-frame suppression step. Their final contact estimates were six frames, 93.09 µm in XY and 4.48 µm in depth apart. Both entries stayed in the table.

| Contact frame | Original score | New score | Original rank | New rank | Strict match in the simulation |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4641 | 0.94804 | 0.94804 | 1,793 | 1,793 | Merger 1470 |
| 4635 | 0.84882 | 0.19348 | 1,880 | 2,007 | None |

The [review screen](review.md) identifies the competing proposal by rank. In the prediction table, `competing_candidate_id` identifies that proposal even after sorting. Its original score is `competing_score`. The unchanged event ID encodes the observed child frame, which may differ from the estimated contact frame.

## How the ranking works

1. Run the usual selection and estimate contact time and position. Keep any [identity suggestions](identity-review.md).
2. At each estimated contact, consider earlier rows in the original review order within **7 frames, 350 µm radial XY and 2,000 µm in depth**, including the boundaries. A shared track ID is unnecessary because linking can break. At 4,000 frames/s the time window extends 1.75 ms in each direction.
3. Let `p` be the highest original score among those rows, or 0 when none qualify. Use the earlier row to break ties. Multiply the current score `q` by `sqrt(1 - p)`. For frame 4635 the calculation is `0.84882 × sqrt(1 - 0.94804) ≈ 0.19348`.
4. Use the original scores for every comparison, then sort once in descending order, preserving input order on ties. The [implementation](../src/ra3d/triplet_fusion.py) uses a spatial index followed by exact tests in physical units. Dense neighborhoods use bounded batches.

These scores prioritize reviews. Check any fixed score cutoff again, especially when nearby collisions occur in quick succession. Two genuinely distinct contacts can fall inside the same window. A lower score cannot correct a timing error or recover a proposal removed earlier.

Read `audit.duplicate_ranking` in `run.json` for the tolerances and number of scores lowered. To recover the original ordering and scores from the complete prediction table, use the saved `rank_before_competition` and `score_before_competition` columns.

```python
import pandas as pd
from ra3d.triplet_fusion import restore_triplet_order

ranked = pd.read_parquet("runs/42/ranked/predictions.parquet")
original = restore_triplet_order(ranked)
print(
    ranked.loc[
        ranked.competing_score > 0,
        ["candidate_id", "review_rank", "competing_candidate_id", "competing_score"],
    ].head()
)
```

## Development results and limitations

Each of the five 6,000-frame recordings has 2,000 simulated mergers. The v6 model and its onset classifier excluded the evaluated recording from fitting. We used the five recordings to choose the ranking rule, including a comparison with a different noise draw (seed 7501). These are development results. Separate simulation seeds and annotated experimental recordings are needed to establish transfer.

The table pools scores across recordings without splitting ties. Each annotated merger and each prediction can be used once. Strict 3D requires an error of at most two frames, 100 µm in XY and 500 µm in depth. Projected matching allows five frames and 350 µm in XY and ignores depth. The [measurement perturbations](triplet-robustness.md) use seed 622913 and are applied **after linking**.

| Input with velocity blending and onset | Strict matches at 10,000 reviews | Projected matches at 10,000 | Strict average precision |
| --- | ---: | ---: | ---: |
| Unchanged | 9,592 → 9,620 | 9,679 → 9,714 | 0.969798 → 0.970099 |
| Missing observations | 9,466 → 9,487 | 9,598 → 9,628 | 0.958499 → 0.958978 |
| Broken tracks | 9,551 → 9,580 | 9,645 → 9,677 | 0.966873 → 0.967316 |
| XY noise | 9,591 → 9,606 | 9,688 → 9,714 | 0.969491 → 0.969734 |
| Depth noise | 9,548 → 9,575 | 9,657 → 9,690 | 0.966469 → 0.966839 |
| Diameter noise | 9,470 → 9,480 | 9,629 → 9,658 | 0.961723 → 0.961711 |
| All five | 9,164 → 9,222 | 9,393 → 9,485 | 0.937926 → 0.939125 |
| All five with [proposal rescoring](triplet-rescorer.md) | 9,226 → 9,281 | 9,440 → 9,516 | 0.944350 → 0.945385 |

At 9,000 reviews the gain on unchanged input was only two strict matches (8,977 → 8,979). Diameter noise slightly reduced average precision despite the gain at 10,000. Without the onset model, strict matches at 10,000 rose from 9,585 to 9,610. Holding the aligned model fixed and changing [the input pipeline](triplet-inputs.md) gave 7,844 → 7,852 on published tracks and 9,185 → 9,196 on updated tracks using the older origin.

On three development controls with 100 mergers per recording, strict matches at 100 reviews stayed at 95, 92 and 91 for recordings 260766, 260748 and 260751 respectively. On 260747, which has no mergers, neither method raised a flag at score 0.5. In lower-rate recordings, check false alerts at the operating threshold before adopting this extra step.

## Cost and replay

Median times for one 6,000-frame recording on an i7-14700K with four CPU threads, native trees, exported v6, velocity blending and onset. We warmed up each arm once and timed eight alternating pairs. Wall time includes loading and writing review files. Other tests ran concurrently, so small differences may reflect load.

| Recording | Proposals | Detector computation | Wall time |
| --- | ---: | ---: | ---: |
| 260740 | 5,494 | 0.426 → 0.431 s | 0.580 → 0.589 s |
| 260751 | 1,928 | 0.388 → 0.403 s | 0.529 → 0.549 s |

Use the [saved folds and training project](triplet-onset.md#repeat-the-measurements). Repeat in a fresh directory without `--downrank-duplicates` for the baseline. The same switch works in `examples/compare_triplet_inputs.py`.

```bash
python examples/stress_triplets.py --project runs/triplet-inputs/aligned.yaml \
  --model models/delayed-inputs/aligned --onset-model models/onset \
  --blend-velocity --downrank-duplicates --tree-device native --cpu-threads 3 \
  --seed 622913 --review-budget 9000 10000 --output runs/ranked-stress

python examples/benchmark_tracks.py --triplets --tracks runs/42/link/trajectory3d.parquet \
  --scene-id 42 --reference models/contact-delayed --alternative models/contact-delayed \
  --reference-onset-model models/onset --alternative-onset-model models/onset \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-velocity \
  --reference-tree-device native --alternative-tree-device native --cpu-threads 4 \
  --alternative-downrank-duplicates --repeats 8 --output runs/42/ranking-time.json
```
