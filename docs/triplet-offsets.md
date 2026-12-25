# Estimate contact time and position from an observed child

A child first detected at frame 103 may already have traveled away from the contact point. For example, a particle moving 80 µm per frame can travel 160 µm in two frames. A two-frame delay alone can put a correctly identified merger outside a 100 µm position tolerance.

The **v4 triplet model** estimates the event frame and location after the [augmented motion verifier](triplet-robustness.md) has chosen and ranked the children. In a standalone run, these estimates leave the scores, selected observations and review order unchanged. The measured child stays available for inspection. Use v3 if you want the observed frame and coordinates themselves. Use [two-sided position refinement](triplet-motion.md#refine-a-child-position-without-refitting) if you want to keep the observed frame and refine only the location.

With v4 through v6, [blend the measured velocity into the XY correction](velocity-blend.md) by adding `--blend-velocity` at inference. On five synthetic recordings this increased strict 3D matches with v5 from 9,558 to 9,570 in the first 10,000 reviews. To change how the detector ranks late observations, [train the v6 verifier](triplet-delays.md).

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

The model version enables the corrections automatically. Omit `--refine-position` for v4. To reuse a compatible trajectory run, add [`--base-run`](triplets.md#combine-with-a-calibrated-run). The combined detector associates proposals using the corrected time and position. Moving a proposal can change the associations and ranking in a combined run. [Giving the base model less weight](triplet-ranking.md) changes only the ranking.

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

## Check the observed particle identities

A proposal can locate a real merger even when the particle assigned as its child was a nearby bystander. The optional **v5** model adds `identity_score` for choosing observations to inspect when the identities of both parents and the child matter. It computes this field after the v4 detector has selected and localized each event. The event score, review rank, coordinates and track IDs remain unchanged.

```bash
ra3d train-triplets --project runs/phase-training.yaml --score-identities \
  --save-fold-models --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output models/triplets-identity
ra3d infer-triplets --model models/triplets-identity --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output runs/42/identity
```

Each training recording needs a nonempty mapping from `(frame, observed_track_id)` to `source_particle_id`. Inference only needs the usual raw tracks. Keep `identity.skops` with the v4 files or use the [numeric export](../src/ra3d/triplet_export.py).

The extra classifier uses the same 277 inputs as the motion verifier. A positive training row must meet both conditions below.

1. The **observed** child lies within two frames, 100 µm laterally and 500 µm axially of an annotated merger.
2. Both mapped parent IDs at `parent_frame` match its unordered parent pair and the mapped child ID at `child_frame` matches its child.

When training on broken tracks, RA3D first associates each retained observation with its original row, then transfers its source label to the fragment ID. The mapping is kept out of the feature table. A missing mapping cannot supply a verified positive. As a result, a low score can reflect measurement gaps or incomplete annotation as well as mistaken identities. Treat the score as a ranking aid and check the tracks before drawing physical conclusions.

For example, to review the likely identities among the first 200 collision proposals, keep the original event ranks and sort only that subset.

```python
import pandas as pd

events = pd.read_parquet("runs/42/identity/predictions.parquet")
shortlist = events.nsmallest(200, "review_rank")
best = shortlist.nlargest(20, "identity_score")
print(best[["candidate_id", "review_rank", "score", "identity_score", "parent_frame", "child_frame"]])
```

In a combined run, an unsupported trajectory proposal has no triplet identity score. Where available, the score refers to the supporting triplet, whose observed IDs can differ from the original trajectory pair.

See [how identity ranking affected 8,000 reviews](identity-review.md) and [how to switch the queue order](review.md#review-likely-particle-identities).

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

For a check across first planes and particle measurements, see [the three-way comparison with v4](triplet-inputs.md#how-do-the-measurements-affect-learned-offsets).

## What changed on five development recordings

We refitted the classifier, verifier and correction models with one entire recording omitted each time. The five synthetic recordings (260740–260744) contain 10,000 annotated mergers in 30,000 frames. We used the [updated, calibrated HoloD3 measurements](tracking-results.md). We chose the method on these recordings. The results measure development performance, with no independent test recording or laboratory data in this comparison.

Projected matches allow five frames and 350 µm in XY, ignoring depth. Strict matches require two frames, 100 µm in XY and 500 µm in Z simultaneously. Both use one-to-one assignment. AP summarizes the full ordering. Review counts below use the first pooled cutoff reaching 9,000 projected matches. A user choosing a cutoff for another instrument needs separate labeled recordings.

| Detector | Projected AP | Strict 3D AP | Best projected F1 | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: |
| Measured child (v3) | 0.98242 | 0.95376 | 0.97059 | 9,014 |
| Estimated contact (v4) | 0.98455 | 0.96616 | 0.97085 | 9,013 |
| Calibrated trajectory model plus v3 | 0.99226 | 0.96390 | 0.97992 | 9,019 |
| Calibrated trajectory model plus v4 | 0.99288 | 0.97150 | 0.98077 | 9,016 |

**The main gain was localization.** All 26,541 standalone proposals retained the same measured children, scores and ranks. V4 placed 8,816 of its 9,000 projected matches on the annotated frame, up from 8,765 for v3. For v4, 8,487 of the 9,000 matches agreed on both parent IDs and the child ID, 351 had incomplete mappings and 162 disagreed on at least one ID.

For the combined detector, we also applied [cutoffs selected on the trajectory training folds](event-projection.md#compare-on-five-omitted-recordings) without retuning them. With v3 the combined list contained 10,167 proposals and 9,589 strict matches. With v4 it contained 10,151 proposals and 9,660 strict matches.

### Timing and position errors on the same events

To separate better location estimates from changed assignments, we kept the 8,487 mergers with three verified identities in the **original v3** selection. We matched each proposal to its original annotation even if a later correction would have changed that match. The table describes this selected subset. It excludes missed events and ambiguous identities.

| Estimate | Exact frames out of 8,487 | Mean absolute frame error | Mean radial XY error (µm) | Mean absolute Z error (µm) |
| --- | ---: | ---: | ---: | ---: |
| Observed child | 8,342 | 0.01991 | 11.92 | 8.57 |
| Two-sided fit, frame unchanged | 8,342 | 0.01991 | 10.20 | 7.41 |
| Learned frame and position | 8,384 | 0.01320 | 9.58 | 5.98 |

To repeat this audit, fit v3 and v4 with the same project, units and calibration, saving all folds. Use the v3 cutoff you want to study. Here we used the v3 development cutoff at 90% recall.

```bash
python examples/compare_triplet_offsets.py --project runs/phase-training.yaml \
  --observed models/triplets-augmented --learned models/triplets-offsets \
  --threshold 0.9311135199098772 --cpu-threads 4 --output runs/paired-errors
```

The script checks the saved folds and input hashes, recomputes the two-sided fit and verifies that both corrections preserve the original child and ranking. It writes per-event errors in `fixed.parquet` and aggregate errors in `summary.json`. Follow the [combined comparison](triplet-motion.md#reproduce-the-measurements) to evaluate each detector with the same trajectory folds.

### Measurement errors and changed inputs

The [stress test](triplet-robustness.md#which-measurement-errors-mattered) varies the linked observations after tracking. The table reports strict AP on the second perturbation draw (seed 622913). We used these scenes and both perturbation draws during development of v4.

| Input perturbation | Measured child | Estimated contact |
| --- | ---: | ---: |
| None | 0.95376 | 0.96616 |
| Missing observations | 0.93107 | 0.95400 |
| Broken links | 0.95085 | 0.96298 |
| XY variation | 0.95379 | 0.96613 |
| Depth variation | 0.95035 | 0.96360 |
| Diameter variation | 0.94150 | 0.95744 |
| All five together | 0.89992 | 0.93145 |

At a fixed score of 0.5 under all five perturbations, both methods selected the same 9,298 proposals. V3 matched 8,719 of the 10,000 events under strict criteria. V4 matched 8,836. The first draw (seed 7501) gave strict AP of 0.90691 and 0.93511. The draws share the same simulated trajectories and annotations.

We also held each calibrated fit fixed and changed the [input tracks from the same holograms](triplet-inputs.md#reproduce-the-comparison). With published tracks, strict AP increased from 0.76360 to 0.79501. With updated measurements at the historical first plane it increased from 0.90275 to 0.91619. At the calibrated first plane it increased from 0.95376 to 0.96616. The choice of measurement pipeline had a larger effect than the correction model.

## Export a small inference model

If you run one command per recording, export the fitted model once. This reduces time spent loading weights. For a long-running Python process, [reuse the loaded detector](triplets.md#run-the-detector). Both approaches support v1 through v6.

```bash
ra3d export-triplets --model models/triplets-offsets --output models/contact
ra3d infer-triplets --model models/contact --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output runs/42/contact
```

Keep the exported directory separate from the fitted model. It contains the original `triplets.json`, the numeric trees in `trees.safetensors` and the hashes in `deployment.json`. The exporter copies no training tables or validation folds. Keep the fitted directory for experiments with saved folds. The export preserves the model identifier in `run.json` and adds the deployment format and weight hash. Checksums detect accidental changes. Obtain all three files from a trusted source.

The [numeric reader](../src/ra3d/triplet_export.py) checks the feature order, array types and dimensions, split indices, child links and missing-value routes before traversal. It retains double-precision cuts, leaf values and the fitted summation order. Use the same pinned scikit-learn version as the fitted model. Select the [optional CPU extension](performance.md#accelerate-the-motion-and-contact-models) with `--tree-device native` for all eligible trees or use [GPU tree scoring](performance.md#score-tree-ensembles-on-a-gpu) for the first classifier.

### Time from linked tracks to review files

Training v4 with the five saved outer folds and the final fit took 9 min 11 s and about 6.5 GiB peak resident memory with eight CPU threads. In a paired four-thread comparison, inference on 6,000 frames (260740) took 1.97 s for the fitted v3 model and 2.34 s for the fitted v4 model. Most of this increase came from loading five extra estimators. Reusing the fitted detectors with tracks in memory took 1.24 s for v3 and 1.30 s for v4 using the native extension.

For v4, the fitted directory excluding validation folds occupied 11,964,326 bytes. The exported model occupied **652,955 bytes**. Median model loading time alone fell from 369 ms to 6 ms in 16 alternating pairs after warm-up.

| Paired v4 comparison | Fitted model (s) | Exported model (s) |
| --- | ---: | ---: |
| Standard CPU for both | 2.326 | 1.947 |
| Native CPU extension for both | 1.930 | 1.543 |
| Standard CPU to native CPU extension | 2.176 | 1.510 |

Each row is a separate experiment. Compare the two columns within a row. We used four threads on an Intel Core i7-14700K, one discarded warm-up per configuration and eight alternating pairs. Other jobs occupied separate CPU cores. Timings include loading weights and tracks and writing the review files. They exclude interpreter startup, hologram analysis, linking and evaluation. The full fit saw this recording during training. We used it here only to check speed and numerical agreement.

For the same fit, CSV and Parquet predictions were byte-identical across the fitted and exported CPU paths and exported GPU path (GeForce RTX 4060 Ti). This check covered 5,312 standalone predictions and 30,315 combined predictions. To repeat the third timing row after installing the extension, run

```bash
python examples/benchmark_tracks.py --triplets --scene-id 260740 \
  --tracks runs/260740/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --reference models/triplets-offsets --alternative models/contact \
  --alternative-tree-device native --cpu-threads 4 --repeats 8 \
  --output runs/offset-export-timing.json
```

The [numerical record](triplet-offsets.json) includes fold hashes, identity counts, both perturbation draws, measurements at each first plane, individual timing passes and output hashes.

### Parallel preparation with a loaded model

The [export timings above](#time-from-linked-tracks-to-review-files) were measured before adding parallel feature preparation. To isolate this later change, we loaded one exported v4 model and the raw table for recording 260740 once. We then timed `TripletDetector.predict` with `tree_device="native"` and four CPU threads. The median fell from **1.275 s to 0.830 s** across 12 alternating pairs, excluding a warm-up. Both versions used the same multithreaded search and tree scoring. This timing excludes weight loading and disk I/O.

The native path now prepares up to 30,000 triplet rows per task. It ranks competing explanations across the entire recording before splitting the retained children into groups of at most 6,000 for trajectory fitting. The two fitting windows are independent. Results return to their original row order before verification and suppression. The feature calculations use at most four workers within the requested thread budget. Short inputs and single-threaded runs keep the serial path.

We compared the fitted model on the standard CPU path with an exported copy of each fold on the native path. The comparison covered the five original recordings and both draws of all six perturbation cases, for 65 runs with 17,295,432 input triplets. All 65 prediction Parquet files matched byte for byte, including scores and corrected coordinates for 626,536 retained proposals. The [individual timings and file hashes](triplet-parallel.json) include two separate benchmarks with file I/O. Disk activity during the stress tests made those wall times more variable.

### Find the child in parallel

The [triplet search](../src/ra3d/triplets.py) tests each eligible pair of parents at one of four frame lags. On a large recording with the [native extension](performance.md#speed-up-inference-on-a-cpu), up to four workers now search for children in blocks of 30,000 parent pairs. They share one read-only grid of observations. Every block searches the whole target frame, so its boundaries cannot hide a child or remove a competing pair. Results are sorted by both parents and the child within each lag before the classifiers see them.

| Measurements in recording 260740 | Triplets scored | Search before → after | Full prediction before → after |
| --- | ---: | ---: | ---: |
| Updated HoloD3, calibrated range | 207,588 | 0.260 → 0.145 s | 0.747 → 0.635 s |
| Same recording with [all five perturbations](triplet-robustness.md#which-measurement-errors-mattered) | 389,831 | 0.406 → 0.223 s | 1.549 → 1.367 s |

These are medians of 12 alternating pairs on four pinned Intel Core i7-14700K cores after one warm-up per version. Full prediction includes the search, feature computation, both classifiers, suppression and all five contact corrections. The raw table and numeric v4 model were already loaded. Both versions used parallel features. The fit excluded recording 260740, unlike the earlier timing above. The perturbation seed was 622913. During another run with concurrent CPU jobs, the original recording took 0.907 s before the search change and 0.772 s after it.

The [timing and replay record](child-search.json) includes both sets of measurements. Across 65 runs all 17,295,432 ordered parent and child tuples agreed with the previous search. All 626,536 final predictions had identical Parquet files to the portable detector. The timing covers one 6,000-frame simulation with two measurement conditions.

To time a loaded detector on your own recording, use the [numeric export](#export-a-small-inference-model) and adjust the scene ID, first plane, event origin and sampling units below.

```python
from statistics import median
from time import perf_counter

from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.tracks import read_tracks
from ra3d.triplet_model import TripletDetector

detector = TripletDetector("models/contact")
raw = read_tracks("runs/42/link/trajectory3d.parquet")
times = []
for _ in range(13):
    start = perf_counter()
    events, audit = detector.predict(
        raw,
        scene_id=42,
        calibration=DepthCalibration(74900, 74900),
        units=Units(),
        cpu_threads=4,
        tree_device="native",
    )
    times.append(perf_counter() - start)
print(audit["triplets"], "candidates", len(events), "proposals")
print(median(times[1:]), "seconds per recording after warm-up")
```
