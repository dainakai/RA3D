# When a track looks like a child before contact

Two overlapping droplets can appear as one large detection before they merge. The v6 detector can then place contact several frames early. The optional **onset classifier** looks along the proposed child's trajectory for evidence of a later transition. It revises the contact frame and XY position together. For a standalone triplet run it keeps the depth, scores, observed IDs and review order.

On five synthetic development recordings, it revised **43 of the first 10,000 proposals**. Nine additional mergers met the strict 3D tolerances and two previously matched mergers fell outside them. Check both gains and losses on labeled recordings before adopting the extra step. [Results and timing](#accuracy-and-cost) · [Numeric record](triplet-onset.json)

## Inspect a revised contact

If several observations point to the same contact after correction, [lower the priority of likely repeats](triplet-duplicates.md). This separate ranking step uses the revised estimates and keeps the original scores for comparison.

In recording 260740, proposal `260740:T:3648:10312` identified two incoming tracks at frame 3645 and nominated track 10312 as the child at frame 3648. The simulator lets us check which particle each measurement came from.

| Frame | Measured diameter on track 10312 | Mapped particle | Interpretation |
| ---: | ---: | ---: | --- |
| 3645 | 14.25 px | 4588 | One of the incoming droplets |
| 3648 | 18.53 px | 4588 | Apparent growth while the parent is still present |
| 3654 | 16.68 px | 4639 | The other parent now has the same observed track ID |
| 3655 | 18.67 px | 4873 | First frame of the merged particle |

The original estimator placed contact at 3648, seven frames early. At 4,000 frames/s that is 1.75 ms. The onset classifier chose 3655. The XY error against merger 1085 fell from 310.67 to 4.47 µm. The collision score stayed at 0.71446. The detector used the measurements and trajectory features alone. We used the particle mapping to interpret the result afterward.

In [visual review](review.md), the slider still starts at the measured child frame. The heading shows the estimated contact and the details show both estimates when the frame changed. A correction can improve localization while the nominated observation still belongs to a parent. Use [identity review](identity-review.md) to check which observations to use for a diameter measurement.

## Run a fitted pair

Use a [v6 detector](triplet-delays.md#fit-and-run) and the onset classifier fitted for that exact model. The detector may be a numeric export. The onset directory contains `onset.json` and `onset.safetensors`. RA3D checks the two models together when loading them.

```bash
ra3d inspect-triplets --model models/contact-delayed --onset-model models/onset

ra3d infer-triplets --model models/contact-delayed --onset-model models/onset \
  --tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --blend-velocity --suggest-identities --cpu-threads 4 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --output runs/42/onset
```

Substitute the actual units and [depth calibration](depth-alignment.md) of the recording. For a direct comparison, omit `--onset-model models/onset` and choose another output directory. For repeated calls in Python, load `TripletDetector("models/contact-delayed", onset_model="models/onset")` once. You can also supply a [proposal rescorer](triplet-rescorer.md) from the same v6 fit.

| Prediction field | Meaning |
| --- | --- |
| `parent_frame`, `child_frame` | Actual observations used to propose the merger |
| `prior_contact_frame`, `prior_contact_x_um`, `prior_contact_y_um` | Original v6 estimates, including velocity blending if requested |
| `candidate_frame`, `x_um`, `y_um` | Final estimates for the standalone detector |
| `onset_margin` | Best frame score minus the prior frame score. Missing when the classifier skipped the proposal. A large margin alone does not imply a revision. |
| `exact_frame_score`, `offset_xy_weight` | Evidence used by the original v6 estimator, before this extra check |

In `run.json`, `audit.onset.checked` counts triplets examined, `proposals` counts possible contact times scored, and `moved` counts actual revisions. In a [combined run](triplets.md#combine-with-a-calibrated-run), compare `prior_contact_frame` with `triplet_frame`. Updating the triplet position can change its association with a trajectory proposal and hence the combined ranking.

## How it chooses a time

1. Start after v6 ranks the candidates, suppresses duplicates and [estimates contact time and position](triplet-offsets.md#how-the-correction-works). Only examine proposals with collision score at least 0.01, original exact-frame score below 0.99 and room for at least three more frames after the original estimate.
2. Try each integer frame within eight frames of the observed child. Require the time to follow the observed parents and stay within the recording. Observations up to twelve frames on either side provide context. Missing samples remain masked.
3. Score each possible frame with the same 80-input classifier. It uses motion and competing proposals, time relative to the end of each parent track, predicted contact times, changes in diameter, XY steps and bends, and observations before and after the proposed transition. Normalize diameter changes by the predicted growth from volume conservation, with a 2 µm floor.
4. Choose the highest score, breaking ties toward the earlier frame. Only move when this frame is **at least three frames later** than the prior estimate and the score exceeds the prior frame's score by **more than 0.25**. The scores for different frames need not sum to one.
5. Use the measured XY at that frame when available. Inside a gap, interpolate between the two surrounding observations. At an end, extrapolate from the nearest observation with the [estimated velocity](velocity-blend.md). Cap displacement from the observed child at 700 µm. This stage never revises depth.

The timing model is designed for offline use. Frame rate changes affect both the physical duration of the search and displacement per frame. A later change of identity on the same track can also produce a false transition. The model cannot recover collisions missed during proposal generation.

## Fit with omitted recordings

Begin with the [calibrated v6 training example](triplet-inputs.md#reproduce-the-comparison). Keep its original model directory with the saved folds. For a new experiment use the project and model paths from your own v6 fit.

```bash
ra3d train-triplet-onset --model models/delayed-inputs/aligned \
  --project runs/triplet-inputs/aligned.yaml --save-fold-models \
  --cpu-threads 6 --output models/onset
```

For one deployment fit, omit `--save-fold-models`. Training checks the original input hashes, units and scene IDs. For each training recording the proposal classifier excludes that recording. When fitting a validation fold, the entire validation recording is also excluded from every inner fit. The onset classifier uses the original proposal model during training even if a rescorer will be enabled later.

For the training label, find the nearest merger using scales of 10 frames, 700 µm on each XY axis and 1,500 µm in Z. Require a valid time within the eight-frame search, an XY distance at most 700 µm and a depth difference at most 750 µm from the observed child. The estimated path at the annotated time must pass within 150 µm in XY. Keep every legal time for that child and label only the annotated frame positive.

The full five-recording fit had 141,705 positive rows among 2,024,917 **candidate times**. Multiple children and perturbed copies can correspond to the same merger. The sample weight is `0.2 + sqrt(q_prior)`, multiplied by 1 for original measurements and 0.25 for each of the [two perturbed copies](triplet-robustness.md). The histogram gradient boosting classifier uses 140 trees of at most 19 leaves, at least 35 examples per leaf, learning rate 0.09 and L2 penalty 2. The numeric weights occupy 67,804 bytes.

## Accuracy and cost

We scored five synthetic recordings, each with 6,000 frames and 2,000 annotated mergers, using the [updated calibrated measurements](triplet-inputs.md) and velocity blending. We pooled the scores and kept ties together. A strict match requires one-to-one assignment within two frames, 100 µm in XY and 500 µm in depth. Gains and losses count **distinct annotated mergers** at the same budget. These recordings and noise tests informed method selection.

| Input after linking | Strict AP, v6 → with onset | Strict matches in 10,000 reviews | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.96817 → 0.96980 | 9,585 → 9,592 | 9 | 2 |
| Added 2% diameter noise | 0.95924 → 0.96172 | 9,454 → 9,470 | 18 | 2 |
| Missing observations | 0.95582 → 0.95850 | 9,451 → 9,466 | 15 | 0 |
| Fragmented tracks | 0.96503 → 0.96687 | 9,540 → 9,551 | 11 | 0 |
| XY noise | 0.96774 → 0.96949 | 9,582 → 9,591 | 11 | 2 |
| Depth noise | 0.96498 → 0.96647 | 9,545 → 9,548 | 8 | 5 |
| All five changes | 0.93541 → 0.93793 | 9,148 → 9,164 | 24 | 8 |

For the original measurements, exact-frame assignments among the first 10,000 reviews rose from 9,236 to 9,245. This counts zero time error under the same strict assignments. With [proposal rescoring](triplet-rescorer.md) already enabled, adding onset estimation raised strict matches from 9,589 to 9,596 on original inputs, from 9,505 to 9,515 with diameter noise and from 9,211 to 9,226 with all five changes.

On the [three lower-rate development recordings](particle-density.md), 100 reviews found 95, 92 and 91 strict matches with onset estimation versus 95, 90 and 90 without it. Each recording had 100 mergers. The original v6 fit and its onset classifier were trained on the five higher-rate recordings.

For the same model trained on calibrated inputs, the published tracks yielded 7,839 → 7,844 strict matches and updated measurements at the historical first plane yielded 9,176 → 9,185. The change in the measurement and linking pipeline was much larger than the extra timing correction.

**Processing time from raw tracks.** Eight alternating runs per configuration after one warm-up each, four CPU threads on an i7-14700K, numeric models and the [native extension](performance.md#speed-up-inference-on-a-cpu). Wall time includes loading weights and tracks and writing review files. Acquisition, reconstruction, linking and interpreter startup are excluded.

| Recording | Triplets checked / retained | Revised | Median computation | Median wall time |
| --- | ---: | ---: | ---: | ---: |
| 260740, omitted from training | 1,427 / 5,494 | 65 | 0.431 → 0.458 s | 0.793 → 0.827 s |
| 260751, denser lower-rate input | 399 / 1,928 | 19 | 0.425 → 0.434 s | 0.867 → 0.879 s |

## Repeat the measurements

The stress test uses seed 622913 after linking. Training uses seed 8903. Both comparisons use a separate model for each omitted scene. Omit `--onset-model models/onset` to obtain the baseline, using fresh output directories.

```bash
python examples/stress_triplets.py --project runs/triplet-inputs/aligned.yaml \
  --model models/delayed-inputs/aligned --onset-model models/onset \
  --blend-velocity --tree-device native --seed 622913 --cpu-threads 3 \
  --review-budget 9000 10000 --output runs/onset-stress

python examples/compare_triplet_inputs.py --projects runs/triplet-inputs \
  --models models/delayed-inputs --trained-on aligned --onset-model models/onset \
  --blend-velocity --tree-device native --threshold 0.5 --cpu-threads 4 \
  --review-budget 9000 10000 --output runs/onset-inputs
```

For timing on your recording, pass the same exported detector to both arms. Add the onset classifier only to the alternative arm. Check that the acquisition settings match your data.

```bash
python examples/benchmark_tracks.py --triplets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --blend-velocity \
  --reference models/contact-delayed --alternative models/contact-delayed \
  --alternative-onset-model models/onset --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 \
  --image-size-px 1024 --reference-tree-device native --alternative-tree-device native \
  --cpu-threads 4 --repeats 8 --output runs/onset-time.json
```

You can also time a matching proposal rescorer on either arm with `--reference-rescorer` or `--alternative-rescorer`. The benchmark records supplemental weight hashes and verifies that repeated predictions within an arm match.
