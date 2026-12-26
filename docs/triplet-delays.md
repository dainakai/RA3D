# Detect a merger when the child first appears late

Consider parents observed at frame 100 and a child first seen at frame 103. A merger at frame 101 can leave the child 160 µm from the contact point if it travels 80 µm per frame. The observed child then misses the usual 100 µm training tolerance. The **v6 triplet model** learns from examples like this alongside the [original motion verifier](triplet-motion.md).

On five simulated recordings with updated HoloD3 measurements, the new ranking found **9,585 strict 3D matches in 10,000 reviews**, compared with 9,570 for v5. Both used the same [velocity correction](velocity-blend.md). The difference was larger when we perturbed the measurements. These recordings guided model selection. Check the effect on your own labeled recordings before changing a review threshold.

On the same five recordings, [changing only the input pipeline and its depth calibration](triplet-inputs.md#compare-the-same-v6-model-on-three-inputs) raised strict 3D AP from 0.79714 on published tracks to 0.91784 with the updated measurements at the historical first plane and 0.96817 with the calibrated interval.

If diameter estimates vary, [try a second classifier before motion fitting](triplet-rescorer.md). On the same tracks with 2% added diameter noise, it improved strict matches from 9,454 to 9,505 in 10,000 reviews.

If two droplets overlap **before** they merge, a large detection may appear several frames early. The [optional onset classifier](triplet-onset.md) checks for a later transition on that track.

## Fit and run

Already have a model directory? [Check its version, units and available options](triplets.md#identify-a-fitted-model), then [generate 128 frames of example tracks](triplet-demo.md) to see how a delayed observation affects the reported position.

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

Read `parent_frame` and `child_frame` to inspect the observed particles and `candidate_frame` for the estimated contact. A high collision score can coexist with a low `identity_score`. To inspect another observation of the same event, add [`--suggest-identities`](identity-review.md#find-a-later-observation-of-the-child). Review the three tracks before using a detection to measure the sizes of the colliding pair.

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

## How sensitive is the gain to measurement errors?

We refitted both recipes with saved folds and ran [the stress test](#reproduce-the-review-budgets) with a second set of perturbations, seed 622913. The table gives strict 3D matches in the first 10,000 reviews on the same five recordings. Each individual perturbation uses the same random draw as its part of the combined stress test.

| Change to the linked observations | v5 | v6 | Difference |
| --- | ---: | ---: | ---: |
| Drop 5% of observations | 9,398 | 9,451 | +53 |
| Break links with probability 0.02 | 9,524 | 9,540 | +16 |
| Add XY noise with standard deviation 0.2 pixels | 9,559 | 9,582 | +23 |
| Add depth noise with standard deviation one slice | 9,533 | 9,545 | +12 |
| Vary diameters by 2% | 9,446 | 9,454 | +8 |
| Apply all five changes | 9,112 | 9,148 | +36 |

With all five changes, strict AP rose from 0.93409 to 0.93541. The gain depended on how the review queue was chosen. Setting each model's cutoff for 90% projected recall on the original recordings, then applying it unchanged to these perturbed measurements, gave **7,073 strict matches in 7,126 reviews for v5** and **7,071 in 7,121 reviews for v6**.

## Combining detectors and reviewing rare events

On the original recordings, [keeping both locations](alternative-positions.md) with trajectory training ranks and weight 0.2 gave 9,666 strict matches with triplets v5 and **9,671 with triplets v6** at 10,000 reviews. Strict AP rose from 0.97960 to 0.98013. At 9,000 reviews the two combinations each gave 8,977 strict matches.

On [a separate development recording with 100 mergers](rare-collisions.md), both triplet versions found 90 strict matches in 100 reviews. Both combinations found 92. Combined strict AP fell slightly from 0.92511 to 0.92484. The standalone and combined v6 cutoffs from the five original recordings were approximately 0.93645 and 0.95048. Each returned 88 proposals, all strict matches, and neither returned a proposal on the empty control. Use the [full-precision cutoffs](triplet-delays.json) for reproduction. A new experiment needs its own validation.

On [three simulations with 100 prescribed contacts each](particle-density.md), the usual combination at weight 1 and the rule retaining both positions at weight 0.2 exchanged places. The former found 94 versus 90 strict matches at 300 particles per frame. The latter found 92 versus 91 at 200 particles per frame. Both found 95 at 100 particles per frame.

## Model size and processing time

The full v6 fit used 393,786 training rows across the original and augmented tables. Its second classifier changed 10,397 labels, including 2,442 on the original tables. Training and saving the full model and five omitted-recording models took 11 min 45 s with eight CPU threads.

| Triplet model | Exported directory for the full fit | Loaded prediction on 6,000 frames |
| --- | ---: | ---: |
| v5 | 783,997 bytes | 0.569 s |
| v6 | 915,274 bytes | 0.587 s |

The timing uses recording 260740, 1,222,686 linked observations, the model fitted without that recording, `--blend-velocity`, and four pinned Intel Core i7-14700K cores with [native inference](performance.md#speed-up-inference-on-a-cpu). We alternated the two methods in 12 pairs after a warm-up for each and report each median. Each call includes proposal search, scoring and localization. Model loading, reading tracks, HoloD3, linking and writing files are excluded. The unexported full v6 fit occupied 16,195,071 bytes excluding folds.

All 26,565 predictions from the five unadjusted validation folds matched the numeric exports exactly. The [verification record](triplet-delays.json) contains model hashes, training counts, both sets of perturbations, control results, cutoffs and individual timings.

A separate [comparison of two native CPU builds](performance.md#compare-two-native-tree-implementations) held the v6 weights fixed. The new tree code reduced loaded inference from 0.616 to 0.532 s on original tracks and from 1.173 to 0.978 s when applying all five measurement changes. To include model loading and file operations, [time the two CPU paths on your recording](performance.md#time-the-exported-v6-models-on-your-recording).

With velocity correction and identity suggestions enabled, [grouping repeated child observations earlier](performance.md#group-repeated-observations-before-fitting-motion) reduced the median from 0.492 to 0.464 s on the original tracks and from 0.973 to 0.891 s under all five measurement changes. This comparison used the same native build for both methods.

The [latest feature and parent search comparison](performance.md#build-triplet-features-and-find-parent-pairs) covers the full call on loaded tracks, including the first classifier. On the original recording without identity suggestions, the median fell from 0.467 to 0.410 seconds.

## Reproduce the review budgets

Use the original fit with saved folds. The numeric export contains the deployment model only. Repeat with a [v5 fit](triplet-offsets.md#check-the-observed-particle-identities) on the same project and a separate output directory.

```bash
python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-delayed --blend-velocity --review-budget 9000 10000 \
  --seed 7501 --cpu-threads 4 --output runs/delayed-stress
```

Read `summaries.clean.metrics.review_budgets.strict_3d` in `summary.json` for the unmodified recordings. Replace `clean` with `diameter` or `all` for the other rows. Repeat with `--seed 622913` and a new output directory for the second draw. The separate `selected` counts use a fixed score threshold. To compare with a trajectory detector, use [the same fold comparison](velocity-blend.md#reproduce-the-comparison-on-saved-folds) with `--triplets models/triplets-delayed`.
