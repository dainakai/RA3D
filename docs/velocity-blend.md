# Use measured velocity to locate a contact

Suppose a child moving 80 µm per frame in X first appears two frames after the estimated merger. Moving back to the contact frame suggests an X correction of −160 µm. If the [learned displacement](triplet-offsets.md) is −120 µm, `--blend-velocity` uses −130 µm before the existing safeguards. It gives measured travel one quarter of the weight. No additional training or model file is needed.

Use this option with a **v4, v5 or [v6](triplet-delays.md) triplet model** when localization matters. In a standalone run, only `x_um`, `y_um` and `offset_xy_weight` can change. The selected particles, their measurements, event frames, Z, scores and review order stay fixed. When combining detectors, a position change can alter which proposals count as neighbors and hence their scores.

## Try it on linked tracks

Start with the [rare-collision example](rare-collisions.md#run-the-comparison). The first command only needs the fitted contact model and raw linked table. The second also uses the v6 trajectory predictions with training ranks from that example. The last command requires annotations. Use the scene ID and calibration for your recording, and choose `--tree-device cpu` if the native extension is unavailable.

```bash
ra3d infer-triplets --model models/contact --tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --blend-velocity --tree-device native --cpu-threads 4 --output runs/velocity

ra3d infer-triplets --model models/contact --tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --blend-velocity --base-run runs/reference --keep-alternatives --base-weight 0.2 \
  --tree-device native --cpu-threads 4 --output runs/velocity-both

ra3d evaluate --predictions runs/velocity-both/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --threshold 0.9466446938004607 --review-budget 90 100 --output runs/velocity-xyz
```

For the example recording, the combined list contains 18,073 proposals. The example cutoff returns 88, all strict 3D matches. Expanding the budget to 90 or 100 reviews finds 89 or 92 of the 100 prescribed mergers. The standalone run finds 90 at a budget of 100. **These counts were unchanged by the velocity option.** Choose a cutoff on separate labeled recordings for your instrument. The example uses the combined score at 90% projected recall on five development recordings.

## How velocity enters the estimate

The [offset code](../src/ra3d/triplet_offsets.py) uses the final signed difference between the estimated event frame and the observed child frame. This includes exact-frame protection, rounding, the five-frame limit and clipping to the interval after the parents and within the recording.

1. Measure the child's XY displacement to its next consecutive observation.
2. If that step is missing, use both parents' incoming steps, weighted in proportion to each measured diameter cubed.
3. If either incoming step is missing too, use displacement from the parents' volume center to the child divided by their frame separation.

Limit the velocity magnitude to 350 µm per frame. Combine 75% of the learned displacement with 25% of the velocity times the signed frame difference. A zero difference therefore shrinks the learned displacement. Apply the usual 350 µm displacement limit and mix with the robust position over the 10–40 µm range. In Python use `TripletDetector.predict(..., blend_velocity=True)`. Inspect `audit.learned_offsets.velocity_blend` in `run.json` for the source counts and the number of capped velocities. The example used 823 child steps, 105 parent estimates and 38 volume-center estimates.

## Where it helped

We compared velocity weights and alternatives on five synthetic recordings (260740–260744, 2,000 mergers each). Each fit omitted the scored recording. These are development results. Strict one-to-one matching allows two frames, 100 µm in XY and 500 µm in Z. Average precision (AP) uses the whole list. The match counts use a pooled budget of 10,000 reviews, keeping ties together.

| Input and detector | Strict AP without → with velocity | Strict matches without → with velocity |
| --- | ---: | ---: |
| Updated HoloD3, calibrated, v5 | 0.96616 → 0.96713 | 9,558 → 9,570 |
| Same, with missing observations | 0.95400 → 0.95454 | 9,391 → 9,398 |
| Same, with diameter noise | 0.95744 → 0.95865 | 9,433 → 9,446 |
| Same, with all five perturbations | 0.93145 → 0.93409 | 9,090 → 9,112 |
| Updated HoloD3, historical first plane, v5 | 0.91619 → 0.91705 | 9,138 → 9,147 |
| Published tracks, v5 | 0.79501 → 0.79558 | 7,806 → 7,818 |
| Calibrated, both positions and training ranks | 0.97916 → 0.97960 | 9,658 → 9,666 |
| Same combination, all five perturbations | 0.95036 → 0.95147 | 9,243 → 9,263 |

The [perturbations](triplet-robustness.md#check-sensitivity-on-saved-folds) used seed 622913 on the same recordings. The [combined runs](alternative-positions.md) used weight 0.2. The calibrated standalone model improved strict AP in four of five recordings. With missing observations, projected matches fell from 9,539 to 9,538 at the same budget. Among [8,487 fixed matches with verified identities](triplet-offsets.md), median radial XY error fell from 4.53 to 4.43 µm while the 95th percentile rose from 34.52 to 34.72 µm.

The [numerical record](velocity-blend.json) includes both rank conventions, the individual development folds, the empty control, input and model hashes, velocity sources and fixed-match errors. The settings are optional. Omitting the flag preserves previous predictions.

## Reproduce the comparison on saved folds

Use [v4 through v6 fitted with `--save-fold-models`](triplet-robustness.md#choose-a-training-command) and [trajectory folds with training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare). The example below uses a separate project for the raw tracks. Omit `--triplet-project` when both detectors were fitted from the same project.

```bash
python examples/compare_triplets.py --project runs/phase-training.yaml \
  --triplet-project runs/aligned.yaml --triplets models/triplets-identity \
  --projection runs/rank-comparison --training-ranks \
  --blend-velocity --keep-alternatives --base-weight 0.2 \
  --review-budget 9000 10000 --cpu-threads 4 --output runs/velocity-folds
```

For each recording, the script checks the training exclusions and loads the model fitted without that recording. It checks the saved observations and reruns localization. A change to a triplet's identity, time, depth, score or order stops the comparison. The script writes corrected triplets under `triplets/` and the combined predictions in the output directory. In `summary.json`, compare `metrics.unadjusted_triplets`, `metrics.triplets` and `metrics.combined`. To check which contacts move above or below your review limit, [audit the saved proposals by parent diameter](recall-by-size.md#compare-detectors-at-the-same-review-budget).
