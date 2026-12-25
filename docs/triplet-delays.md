# Detect a merger when the child first appears late

Consider parents observed at frame 100 and a child first seen at frame 103. A merger at frame 101 can leave the child 160 µm from the contact point if it travels 80 µm per frame. The observed child then misses the usual 100 µm training tolerance. The **v6 triplet model** learns from examples like this alongside the [original motion verifier](triplet-motion.md).

On five simulated recordings with updated HoloD3 measurements, the new ranking found **9,585 strict 3D matches in 10,000 reviews**, compared with 9,570 for v5. Both used the same [velocity correction](velocity-blend.md). The difference was larger when we perturbed the measurements. These recordings guided model selection. Check the effect on your own labeled recordings before changing a review threshold.

## Fit and run

Prepare at least three [independent training recordings](phase-training.md#prepare-five-development-scenes). Use the raw linked observations in `candidate_tracks`, or in `tracks` if that is the only table. Each recording needs complete event annotations and a nonempty [mapping from observations to particle identities](triplet-offsets.md#check-the-observed-particle-identities). If you have no identity labels, the [v4 contact model](triplet-offsets.md) accepts a mapping with headers only.

```bash
ra3d train-triplets --project runs/phase-training.yaml --verify-delays \
  --save-fold-models --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 8 --output models/triplets-delayed

ra3d export-triplets --model models/triplets-delayed --output models/contact-delayed

ra3d infer-triplets --model models/contact-delayed --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --blend-velocity \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/delayed
```

Use the actual acquisition values for your experiment. At 4,000 frames/s, two frames represent 0.5 ms. The model measures delays in frames and travel in µm per frame. Changing `--fps` does not rescale the learned behavior.

`--verify-delays` includes the v5 identity classifier, learned offsets and augmented motion training. Keep `delayed.skops` alongside the other fitted files. The exported model contains both verifiers and needs only the linked tracks for inference. The paper download does not contain these weights.

The two motion options affect different results.

| Option | When to set it | What can change |
| --- | --- | --- |
| `--verify-delays` | Training | Collision scores, review order and which nearby proposals survive |
| `--blend-velocity` | Inference | Contact XY and the weight placed on that correction. The standalone ranking stays fixed |

Read `parent_frame` and `child_frame` to inspect the observed particles and `candidate_frame` for the estimated contact. A high collision score can coexist with a low `identity_score`. [Review the three tracks](identity-review.md) before using a detection to measure the sizes of the colliding pair.

## How the extra verifier learns

Both classifiers read the same [277 features](triplet-motion.md#what-the-second-classifier-checks). They share candidate generation, competition between different lags and robust trajectory fits. Each uses 220 boosting rounds, at most 23 leaves per tree, learning rate 0.07, a minimum of 20 examples per leaf and L2 penalty 2.0.

1. The original training label is positive if the observed child lies within two frames, 100 µm in XY and 500 µm in Z of a merger. Keep every original positive and its [measurement weight](triplet-robustness.md#what-changes-during-training).
2. For an original negative, try a contact one frame and then two frames before the child. The proposed time must be **strictly after** the parents. A one-frame gap between parents and child offers no extra contact time.
3. Estimate XY velocity from the child's next step. If unavailable, use the incoming steps of both parents weighted by diameter cubed. Otherwise use the displacement from their volume center to the child divided by the observation gap. Limit speed to 350 µm per frame. Subtract the estimated travel from the measured XY, limiting the total correction to 350 µm. Keep Z fixed.
4. At that **exact earlier frame**, require an annotated contact within 100 µm laterally and 500 µm axially. In the second classifier only, give the first such match a positive label and one quarter of its original weight. Each child contributes once to each fit. An unrelated nearby contact can also meet this rule.
5. Average the two classifiers' log odds and apply the logistic function once. Sort by this score before [suppressing nearby duplicates](triplets.md#how-the-model-works). Estimate contact time, position and identity support for the retained observations as in v5.

The training labels use the recording's annotations. Inference uses observations only. In `triplets.json`, inspect `scenes.<id>.motion.additional_delayed` for the extra positive rows on original measurements and `motion.augmented` for the perturbed copies. These counts include multiple candidate observations for the same merger. In `run.json`, `audit.delayed_verification.children` counts children scored by both verifiers before suppression.

## What changed in development

We used recordings 260740–260744, each with 2,000 prescribed mergers, measured with [phase-overlap HoloD3 and depth calibration](tracking-results.md). All stages excluded the scored recording. The initial classifier producing each training table also excluded the recording supplying that table. The comparison uses a single pooled limit and keeps equal scores together. Strict one-to-one matching allows two frames, 100 µm in XY and 500 µm in Z. Average precision (AP) uses all score thresholds.

| Measurement condition | Strict AP, v5 → v6 | Strict matches at 9,000 reviews | Strict matches at 10,000 reviews |
| --- | ---: | ---: | ---: |
| Original | 0.96713 → 0.96817 | 8,974 → 8,976 | 9,570 → 9,585 |
| 2% diameter variation | 0.96010 → 0.96130 | 8,897 → 8,902 | 9,441 → 9,462 |
| [All five perturbations](triplet-robustness.md#check-sensitivity-on-saved-folds) | 0.93756 → 0.93914 | 8,701 → 8,712 | 9,143 → 9,192 |

Training used seed 8903 for augmentation. The table uses seed 7501 for evaluation. On original measurements, strict AP increased on every recording. With all five perturbations it fell slightly on 260743. Reviewing the entire list under those perturbations gave 9,515 strict matches with v6 and 9,518 with v5. The advantage depended on the review budget.

We also tested a second model trained with unchanged labels and a different random seed. Averaging its log odds with v5 gave 9,573 strict matches on original measurements and 9,138 under all perturbations at 10,000 reviews. Reducing the weight of likely delayed negatives in a single model gave 9,578 and 9,163. The [selection results](delayed-labels.json) include alternative training weights, a longer delay and both matching criteria. These comparisons reuse the same physical recordings.

## Reproduce the review budgets

Use the original fit with saved folds. The numeric export contains the deployment model only. Repeat with a [v5 fit](triplet-offsets.md#check-the-observed-particle-identities) on the same project and a separate output directory.

```bash
python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-delayed --blend-velocity --review-budget 9000 10000 \
  --seed 7501 --cpu-threads 4 --output runs/delayed-stress
```

Read `summaries.clean.metrics.review_budgets.strict_3d` in `summary.json` for the unmodified recordings. Replace `clean` with `diameter` or `all` for the other rows. The separate `selected` counts use a fixed score threshold. To compare with a trajectory detector, use [the same fold comparison](velocity-blend.md#reproduce-the-comparison-on-saved-folds) with `--triplets models/triplets-delayed`.
