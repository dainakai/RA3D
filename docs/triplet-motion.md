# Verify a possible merger from its motion

A parent can stay visible after an apparent collision. Its size and position for a single frame may be consistent with a merged droplet. The optional **motion verifier** checks how both incoming particles and the proposed child move over several frames. It also compares nearby proposals. It runs on the same raw tracks as the [single-stage detector](triplets.md), including tracks where the child has a new ID.

On five synthetic development recordings, the verifier reduced unmatched proposals from **394 to 23** at 9,000 projected matches. The number of matches on the exact annotated frame fell from 8,733 to 8,664. If contact time matters, inspect neighboring frames and report the timing error separately.

## Run on a linked recording

Use the [installation instructions](../README.md#install) and an unsmoothed [HoloD3-Linker table](triplets.md#run-the-detector). A verified model directory contains `triplets.json`, `triplets.skops` and `motion.skops` from one fit. The loader reads the model version, checks both files and applies both classifiers automatically. The paper weights and the single-stage model do not contain the verifier.

```bash
ra3d infer-triplets --model models/triplets-motion --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/verified
ra3d review --run runs/42/verified
```

Replace the example acquisition parameters with yours. The output retains all three observed IDs, the parent and child frames, the first classifier's `triplet_initial_score` and the final `score` used to order the review. The final score estimates support for a nearby contact. More than one row can support the same physical event. Use separate labeled recordings to choose a cutoff. A cutoff from single-stage predictions has a different meaning.

For more coverage, add `--base-run runs/42/projected` to inference, with a fresh output path and a [calibrated trajectory run](triplets.md#combine-with-a-calibrated-run) on the same measurements. This applies the existing combination rule to the verified scores.

## What the second classifier checks

1. Generate the [four-lag triplets](triplets.md#how-the-model-works) and score all of them. Keep the best candidate for each child ID and frame if its initial score is at least 0.003. Weaker alternatives down to 0.001 supply context. These gates replace the single-stage cutoff of 0.01.
2. Compare scores across the four lags and count competing parent pairs. Look for other peaks within 12 frames and 2,000 µm in depth, including repeated proposals on the same track. Frequent detections on either side of a proposed contact can indicate a persistent particle.
3. Fit each incoming trajectory over frames −12 to −2 and the child over +2 to +12. Repeat with −26 to −5 and +5 to +26. Each fit uses observation times, medians for the initial slope and lower weights for large residuals. With fewer than two observations, position and velocity remain missing.
4. Compare the extrapolated child with the parents' volume-weighted center and velocity. Check diameter growth, closest approach, surface separation and the timing of the transition within eight frames of the proposal. For a continuing track, compare the incoming and outgoing paths. A new child track uses the larger parent as a reference for that comparison.
5. The [second classifier](../src/ra3d/triplet_motion.py) has 277 inputs, including the original 115. It uses 150 boosting rounds, learning rate 0.07, at most 15 leaves, at least 20 rows per leaf and L2 regularization 2.0. Sort by the new score **before** applying the original five-frame, 350 µm XY and 2,000 µm Z suppression rule. There is no second minimum score.

The verifier selects among observed positions and times. The [v4 detector](triplet-offsets.md) can then estimate contact between the measured frames. It cannot recover a contact excluded by the initial search. The training targets allow a two-frame offset, which can favor a neighboring observation over the exact frame.

## Refine a child position without refitting

Add `--refine-position` to `ra3d infer-triplets` when using a motion verifier (v2 or v3). The measured child coordinate is the default. This option reuses the incoming and outgoing lines already fitted for verification. It changes positions **after suppression**. In a standalone run the candidate IDs, frames, scores and ordering stay fixed. With `--base-run`, the new coordinates also affect which trajectory event receives support.

For each retained child, [the implementation](../src/ra3d/triplet_position.py) takes the median along each axis across the measured child, two parent volume centers and two outgoing child estimates at that frame. It ignores missing estimates. The median replaces depth only if at least one incoming and one outgoing estimate lie within 250 µm of it in Z. When both sides have an estimate within 25 µm of the median in XY, the output averages the measured and median XY. A single path observed in both windows cannot satisfy this check on its own.

The table retains `child_x_um`, `child_y_um` and `child_z_um` in the calibrated coordinate system. `triplet_refined_z` and `triplet_refined_xy` indicate whether each check passed. In a combined run these fields describe the supporting triplet. Read `triplet_action` to see whether its location became the final location. The run records counts under `audit.position_refinement`.

On five synthetic development recordings, the [augmented verifier](triplet-robustness.md) returned 26,541 proposals. Depth had support for 15,714 and XY for 11,609. At 9,014 reviews, the original positions matched 9,000 events under the projected criterion. We kept the same 8,487 matches with both parents and the child identified and compared their coordinates. Mean absolute depth error fell from **8.57 to 7.41 µm**. Mean XY distance fell from **11.92 to 10.20 µm**.

| Strict 3D average precision, same five development scenes | Measured child | Refined position |
| --- | ---: | ---: |
| Augmented verifier on the original tracks | 0.95376 | 0.95478 |
| Combined with trajectory predictions | 0.96390 | 0.96495 |
| Augmented verifier with all perturbations, seed 7501 | 0.90691 | 0.90791 |
| Same perturbations, seed 622913 | 0.89992 | 0.90150 |

[Per-fold counts, prediction hashes and detailed metrics](triplet-position.json) include both perturbation draws. For the [saved-fold stress check](triplet-robustness.md#check-sensitivity-on-saved-folds), add `--refine-position` to `examples/stress_triplets.py` and use a fresh output directory. On the clean pass the script restores the measured coordinates and verifies every saved prediction before reporting results on refined locations.

## Refit without sharing recordings between stages

Prepare the [development project](phase-training.md#prepare-five-development-scenes) and keep final test recordings out of the training split.

```bash
ra3d train-triplets --project runs/phase-training.yaml --validate --verify-motion \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output models/triplets-motion
```

The final verifier learns from first-stage scores produced by leaving each training recording out in turn. A child is positive if any annotated event falls within two frames, 100 µm in XY and 500 µm in Z. Several children may satisfy this during training. Evaluation still requires one-to-one matching. Across five recordings the first stage examined 1,017,032 triplets. Of 51,867 selected child observations, 15,536 qualified as positive.

With `--validate`, an entire recording is held out from **both** fits for each evaluation fold. For example, to evaluate 260740, the first stage trains on 260741–260744. To construct the verifier's training rows for 260741, a separate first stage trains on 260742–260744. This repeats for each of the four remaining recordings. A fit omitting two recordings can serve both corresponding folds. The manifest records every training set. Omitting `--validate` skips the outer evaluation and still uses out-of-recording scores to fit the verifier.

If changes in diameter or broken links are common in your data, see [training with measurement perturbations](triplet-robustness.md). The optional `--augment-measurements` recipe keeps the same inference inputs and gives greater weight to contacts on the annotated frame.

### Reuse a fold on another measurement of the same scene

Add `--save-fold-models` to `train-triplets` to run validation and keep each fitted detector. This works for both the single-stage model and the verifier. For a recording numbered 260740, the result separates three uses of the fit.

| Path under the model directory | Use |
| --- | --- |
| `folds/scene260740.parquet` | Original predictions without training on 260740 |
| `folds/scene260740/` | Model for replaying 260740 or scoring a new measurement of it |
| `triplets.json` and weights at the top level | Model fitted on **all** training recordings for future acquisitions |

For example, use `--model models/triplets-motion/folds/scene260740` with `infer-triplets` to score a different tracking run of that recording. Supply the first plane for the **new** measurements and keep the event origin fixed. Reusing the top-level fit for this comparison would expose the detector to the evaluation recording. The training manifest identifies both the saved model and its validation table by SHA-256.

## Development results

These results pool 10,000 prescribed events from five synthetic recordings with [calibrated phase-overlap HoloD3](tracking-results.md). We used these same recordings to select the gates, features and target tolerance. The earlier [single-stage results](triplets.md#accuracy-and-speed) and the new results use the same observations and truth. See the [measurement record](triplet-motion-development.json) for model settings, file hashes, counts and timings.

| Method | Proposals | Projected AP | Strict 3D AP | Best projected F1 | Reviews for 9,000 projected matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projected trajectory model | 151,239 | 0.96256 | 0.82412 | 0.94059 | 9,176 |
| Single-stage triplets | 16,428 | 0.96699 | 0.93211 | 0.93083 | 9,394 |
| Verified triplets | 26,561 | 0.98219 | 0.95126 | 0.96646 | 9,023 |
| Trajectory model plus verified triplets | 151,566 | 0.99061 | 0.95948 | 0.97771 | 9,027 |

Projected matching allows five frames and 350 µm in XY. Strict 3D matching allows two frames, 100 µm in XY and 500 µm in Z. Review counts use the first point reaching 90% recall on each pooled curve. Combining both methods gave the highest AP, while the verifier alone needed four fewer reviews at that one operating point.

At the trajectory model's original training cutoffs, the combined ranking matched 9,773 events and left 302 unmatched proposals. The trajectory model alone matched 9,029 and left 194 unmatched. Of 765 collisions with both parents at least 200 µm in diameter, the combined method matched 715 by projected location and 678 by strict 3D location.

**Particle identities.** Among 9,023 standalone reviews at the pooled development cutoff of 0.8226923432293238, 8,944 met the strict 3D criterion. Of the 9,000 projected matches, 8,449 had all three physical IDs verified, 360 lacked at least one mapping and 191 disagreed on one or more IDs. To repeat the [identity audit](triplets.md#which-particles-were-involved), substitute the verified model directory and this cutoff. The same command can audit another labeled recording with an independently chosen cutoff.

For a [comparison of the same collision detector on different measurements](triplet-inputs.md), we also ran these saved fold models on published tracks and a second HoloD3 run at the historical first plane.

## Time from tracks to a review directory

Before parallelizing the neighbor search, the full five-scene models processed recording 260740 on an Intel Core i7-14700K with four CPU threads. Each timed call loaded the model files and the required tracks, then wrote a complete review directory. The combined run created its own compact trajectory predictions. We excluded interpreter startup, reconstruction, particle detection, linking, smoothing and evaluation.

| Method | Output proposals | Median of six passes | Range |
| --- | ---: | ---: | ---: |
| Projected trajectory model | 30,266 | 8.22 s | 8.17–13.42 s |
| Verified triplets | 5,303 | 1.97 s | 1.94–3.29 s |
| Both | 30,318 | 10.00 s | 9.96–10.09 s |

Verified triplets reduced the median time by **76.0%** relative to the trajectory model. Combining both models increased it by 21.6%. The benchmark warmed each pipeline once, rotated all six execution orders and checked that the prediction CSV was identical for every pass of a given method. The fourth pass of each standalone method was unusually slow. Both are included in the reported ranges and medians.

### Parallel search

Current versions also use `--cpu-threads` for spatial queries with at least 8,192 points. Smaller queries run in a single thread. Each saturated query still retrieves every neighbor. The optimization preserved all candidate fields and 115 first-stage features across **1,017,032 development triplets**.

In a [separate paired benchmark](triplet-search-timing.json) on 260740, the same four-thread verified detector went from **1.95 to 1.75 s** median time per recording. The single-stage detector went from **1.62 to 1.41 s**. We alternated the order over eight timed passes of each implementation after warmup and checked every output CSV against its earlier reference. The comparison changed only the search worker count. Both versions kept four threads for classification. Setting `--cpu-threads 1` changes both stages.

### Score triplets on a GPU

Add `--tree-device cuda:0` to `infer-triplets` to run the 115-input classifier on an NVIDIA GPU with [PyTorch and Triton](performance.md#score-tree-ensembles-on-a-gpu). Candidate generation and motion verification remain on the CPU. The first classifier produced exactly the same scores for all 1,017,032 development triplets on both devices. This check used the final model on its training inputs to test numerical agreement.

We timed both choices on recording 260740 with four CPU threads and a GeForce RTX 4060 Ti. Each run loaded the weights and tracks and wrote a complete review directory. The median for verified triplets went from **2.07 to 1.89 seconds**. The single-stage median went from **1.63 to 1.45 seconds**. Every prediction CSV was identical between devices for the same model.

The [individual timings](cuda-tree-timing.json) include the first call separately. For the single-stage model that call took 2.17 seconds on the GPU and 1.63 seconds on the CPU. For a single short recording, startup and kernel compilation may outweigh the time saved. Other training jobs used separate CPU cores and another GPU. Compare the two devices within this run, since the earlier parallel-search benchmark ran under a different load.

To repeat the comparison, use the same model directory twice. The script alternates CPU and GPU order across eight pairs after one warm-up per configuration. It stops if predictions change.

```bash
python examples/benchmark_tracks.py --triplets --scene-id 260740 \
  --tracks runs/260740/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --reference models/triplets-motion --alternative models/triplets-motion \
  --alternative-tree-device cuda:0 --cpu-threads 4 --repeats 8 \
  --output runs/verified-device-timing.json
```

### Reproduce the measurements

Reproduce the comparison after preparing the [projected folds](event-projection.md#compare-on-five-omitted-recordings). For the timing run, `models/phase-timing` is the all-training-scene [contact timing model](contact-timing.md).

```bash
python examples/compare_triplets.py --project runs/phase-training.yaml \
  --triplets models/triplets-motion --projection runs/outer-projection \
  --output runs/verified-comparison
python examples/benchmark_triplets.py --scene-id 260740 \
  --tracks runs/260740/smoothed.parquet --candidate-tracks runs/260740/link/trajectory3d.parquet \
  --trajectory models/phase-timing --triplets models/triplets-motion \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --repeats 6 --output runs/verified-timing.json
```
