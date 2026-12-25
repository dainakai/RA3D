# Estimate contact time and position from an observed child

A child first detected at frame 103 may already have traveled away from the contact point. For example, a particle moving 80 µm per frame can travel 160 µm in two frames. A two-frame delay alone can put a correctly identified merger outside a 100 µm position tolerance.

The **v4 triplet model** estimates the event frame and location after the [augmented motion verifier](triplet-robustness.md) has chosen and ranked the children. In a standalone run, these estimates leave the scores, selected observations and review order unchanged. The measured child stays available for inspection. Use v3 if you want the observed frame and coordinates themselves. Use [two-sided position refinement](triplet-motion.md#refine-a-child-position-without-refitting) if you want to keep the observed frame and refine only the location.

## Run a fitted model

A trained directory contains `triplets.json`, `triplets.skops`, `motion.skops` and `offsets.skops`. Keep these files together. The loader checks the recipes, feature names and weight hashes. Use a trusted source for the entire directory. The paper model download does not include this fit.

```bash
ra3d infer-triplets --model models/triplets-offsets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/offsets
ra3d review --run runs/42/offsets
```

Use the raw linked observations with their [measured depth and diameter corrections](upstream.md). Replace the example distances, frame rate and sampling parameters with the actual acquisition values. The detector applies the first-plane conversion once. A changed frame rate changes both the time represented by a lag and the displacements the fitted trees expect. Check labeled data at the new rate.

The model version enables the corrections automatically. Omit `--refine-position` for v4. To reuse a compatible trajectory run, add [`--base-run`](triplets.md#combine-with-a-calibrated-run). The combined detector associates proposals using the corrected time and position. Moving a proposal can change the associations and ranking in a combined run.

## Read the output

| Column | Interpretation in a standalone run |
| --- | --- |
| `parent_frame` | Frame in which both incoming particles were observed |
| `child_frame`, `candidate_frame_raw` | Observed child frame used for the three track IDs and stable candidate ID |
| `candidate_frame` | Estimated time of contact, rounded to an integer frame |
| `child_x_um`, `child_y_um`, `child_z_um` | Measured child position in the calibrated event coordinate system |
| `x_um`, `y_um`, `z_um` | Estimated contact coordinates in micrometres |
| `score` | Verifier score that determines the review order |
| `exact_frame_score` | Separate estimate of support for keeping the observed frame |
| `offset_xy_weight` | Weight on the learned XY estimate, between zero and one |

For example, with `parent_frame=96`, `child_frame=103` and `candidate_frame=101`, the observation lag is seven frames. Look up the child ID at 103 and compare time against annotations at 101. The [review app](review.md) displays both frames and places the yellow movie border at 103. A track may change role or be missing at 101. Use `candidate_id` to join a label to the original proposal.

In combined results, `candidate_frame_raw` on a matched trajectory row retains its original pair frame. Read `child_frame` for the measured child and `triplet_frame` for its estimated contact. For `triplet_action=supported`, the triplet contributed to ranking and the trajectory supplied the reported location. For `localized` or `added`, the triplet supplied the reported location. Rows with no supporting triplet have empty child fields.

## Train and check the model

Use a [training project](phase-training.md#prepare-five-development-scenes) with raw tracks, exhaustive event labels and observation mappings. Provide at least three independent training recordings to run nested validation. Keep the final evaluation recordings separate.

```bash
ra3d train-triplets --project runs/phase-training.yaml --learn-offsets \
  --save-fold-models --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output models/triplets-offsets

python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-offsets --seed 622913 --threshold 0.5 \
  --cpu-threads 4 --output runs/stress-offsets
```

`--learn-offsets` includes measurement augmentation and motion verification. To measure the effect of the corrections alone, fit [v3](triplet-robustness.md#choose-a-training-command) on the same project. Compare each pair of saved `folds/scene*.parquet` files by candidate ID. Check the measured child, parent IDs and scores first. Then measure frame error and XY and Z distances for the same assigned contacts, alongside [projected and strict 3D average precision](performance.md). A change in position can change which annotation receives a match.

## How the correction works

1. **Prepare omitted-scene examples.** The offset models use the same 277 motion features and initial scores as the verifier. The initial fit excludes the recording that produced the features. During outer validation it also excludes the entire evaluation recording. The offset models never train on verifier predictions made on its own training data.
2. **Assign targets.** For each eligible child before suppression, find the closest annotated event in scaled frame and XYZ coordinates. The scales are 5 frames, 350 µm on each lateral axis and 1,500 µm in depth. Keep that assignment only if the absolute time difference, radial XY distance and absolute Z difference all meet those limits. Several observations can describe the same merger. These training assignments are separate from one-to-one evaluation.
3. **Fit four residuals and a frame classifier.** The [offset models](../src/ra3d/triplet_offsets.py) predict annotated minus observed frame, X, Y and Z. A binary classifier learns whether the observed frame was exact. Each model uses 150 boosting rounds, at most 23 leaves per tree, at least 18 examples per leaf, learning rate 0.08 and L2 regularization 3. For initial score `q`, the training weight is `case_weight × (0.2 + √q)`. The [case weights](triplet-robustness.md#what-changes-during-training) are 1 for original measurements and 0.25 for each perturbed version. If all timing examples share one class, the model stores that constant decision.
4. **Correct only retained proposals.** The frame stays fixed when the exact-frame score is at least 0.5. Otherwise round the estimated shift, limit it to five frames in either direction, and keep the result after the observed parent pair and within the recording. The depth shift is limited to 1,500 µm. The learned XY displacement is limited to 350 µm in radial distance.
5. **Preserve small spatial corrections.** At a predicted XY shift of at most 10 µm, use the [two-sided estimate](triplet-motion.md#refine-a-child-position-without-refitting), which falls back to the measured child if support is missing. At 40 µm or above, use the learned estimate relative to the child. Interpolate linearly in between.

Inspect `audit.learned_offsets` in `run.json` for the number of changed frames, shifts clipped at observation boundaries, frames protected by the classifier and positions using both motion directions. The model cannot create a missing proposal. Its corrections assume the training measurements and event annotations are consistent in time and distance.
