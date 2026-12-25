# Refit image detection and event ranking together

An image detector trained on new particle measurements can select different pairs and times. To train the second-stage event model on those proposals, first score each training scene with image classifiers, attention and coordinate regressors fitted without that scene. Fitting a reranker to deployment predictions on its own training data would give it an unrealistically easy task.

Use this workflow with complete event truth for at least **three independent training scenes** and a separate final test set. Each remaining training subset must supply positive and negative candidates, including the single-scene fits in a three-scene project. For the simpler path using published proposals, see the [released motion model](image-context.md). For training without images, see [trajectory-only training](phase-training.md).

## Prepare the image project

Follow [custom data preparation](custom-data.md#prepare-independent-scenes-and-train). For the phase-overlap measurements, start with [five audited scenes](phase-training.md#prepare-five-development-scenes). Use both the linked and smoothed tables for every scene. Their `track_id` and `frame` keys must coincide. The identity mapping must come from those same linked tracks.

Create an RA3D [acquisition file](custom-data.md) for each recording. For the calibrated synthetic comparison, the two-camera collision crops use a 74,900 µm first plane, 100 µm spacing, 12 phase retrieval iterations and padding to 2,048 pixels. HoloD3 detection has its own settings. Point the collision project to the RA3D acquisition files. If using the phase training template, the following builds a separate image project and leaves the trajectory project intact.

```bash
python - <<'PYTHON'
from pathlib import Path
import yaml
root = Path("runs")
cfg = yaml.safe_load((root / "phase-training.yaml").read_text())
for scene in cfg["scenes"]:
    scene["acquisition"] = f"{scene['id']}/acquisition.yaml"
    scene.pop("units", None)  # read the calibration from acquisition.yaml
with (root / "phase-image.yaml").open("x") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PYTHON

ra3d prepare-training --project runs/phase-image.yaml --output runs/image-data \
  --cpu-threads 4 --device cuda:0
ra3d train --prepared runs/image-data --output models/image \
  --cpu-threads 4 --device cuda:0
```

Replace `cuda:0` with `cpu` for CPU execution. A supplied image bank must cover the new selection. Even with identical tracks, an older model may have requested different crops. A missing measurement is not a negative label. Use the original image pairs to rebuild any incomplete bank.

## Generate scene-excluded proposals

Keep the local training directory intact, including `checkpoints/` and `oof_*.npy`. The command needs the training run that produced those scores with `train --prepared`. Use the default fresh scoring path.

```bash
ra3d cross-fit-images --prepared runs/image-data --model models/image \
  --output runs/image-folds --cpu-threads 4 --device cuda:0
```

For each held-out scene A, the [fold builder](../src/ra3d/image_folds.py) does the following.

1. Verify training-table hashes and upstream scene exclusions, then replay the three base classifiers trained without A. The resulting probabilities must agree exactly with the saved out-of-fold scores for A.
2. When constructing attention inputs for another scene B, train the three base classifiers without **both A and B**. The same ensemble supplies both directions for this excluded pair. With five scenes there are ten unordered pairs, so this step fits 30 additional classifiers.
3. Fit attention, normalization and four coordinate regressors on the other scenes. Apply these to A, preserving its original proposal IDs, raw coordinates and ensemble score. The deployment attention and coordinate weights never score these training proposals.

The output contains `scene<ID>/predictions.parquet`, `scene<ID>/fold.json`, a shared `cache/` and a final `folds.json`. Rerun the same command after an interruption. Matching completed pair scores and fold predictions can be reused. Changed inputs, model, device or CPU thread counts require a new output directory.

## Train the event model

```bash
ra3d train-reranker --prepared runs/image-data --image-folds runs/image-folds \
  --event-context --validate --cpu-threads 4 --output models/image-context
```

The [event model](image-context.md#how-the-additional-model-works) uses raw and smoothed tracks to refine coordinates and rerank the corrected proposals. Omit `--event-context` to train a score-only model from smoothed tracks. To include the change along the continuing track, replace `--event-context` with [`--contact-timing`](contact-timing.md#use-image-evidence-as-well) and choose a fresh output directory. The same image folds support all three versions.

Read `development_conditional_on_prepared_proposals` in `reranker.json`. The `image` row uses the custom scene-excluded predictions. For the context option, `corrected` isolates the second coordinate estimate and `context` adds ranking. Each validation scene stays outside these fits and measurements. Training scenes can still share information through intermediate fitted models. In particular, the upstream screening tables are fixed while the image stages are cross-fitted. Use these results for model selection.

## How much does reranking change the review list?

We remeasured five training recordings with [HoloD3 and HoloD3-Linker](tracking-results.md) and refitted the image model on the same 74,900 µm reconstruction start. The 30,000 paired frames contain 10,000 prescribed mergers. Screening selected 595,306 candidate rows for image feature extraction. We could reuse 464,208 measurements with matching track keys and geometry. We reconstructed the remaining 131,098 and independently recalculated 640 overlapping rows, with exact agreement on all 15 image features.

The fitted image cascade proposed 138,320 events across the five inner folds. Each event model received the same original candidates. The first row uses the refitted image cascade alone. For each coordinate model, the intermediate row keeps the image scores unchanged to show the effect of shifting contact time and location. The next row also updates the ranking.

| Method | Projected AP | Best F1 | Strict 3D AP | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: |
| Refit image cascade | 0.93504 | 0.90857 | 0.73845 | 10,290 |
| Motion v1, scores only | 0.94687 | 0.92392 | — | 9,550 |
| Motion v2, updated coordinates only | 0.94612 | 0.91332 | 0.80062 | 9,838 |
| Motion v2, updated coordinates and scores | 0.96271 | 0.94234 | 0.80300 | 9,158 |
| Motion v3, updated coordinates only | 0.94698 | 0.91415 | 0.80974 | 9,815 |
| Motion v3, updated coordinates and scores | 0.96401 | 0.94377 | 0.81564 | 9,126 |

At 90% recall, the complete timing model reduced unmatched reviews from **1,290 to 126**. The gain in projected AP over motion v2 occurred in all five recordings and ranged from 0.00035 to 0.00188. The table uses the [projected and strict event tolerances](performance.md#evaluation-rules). Strict AP was not computed for the score-only fit. The optional [projection from incoming and outgoing trajectories](event-projection.md) is off throughout this comparison.

These are **conditional development measurements**. Earlier fits that supplied the inputs overlap across training folds. The review counts come from sweeping the threshold on the pooled development scores. They do not predict the exact workload at a fixed threshold on a new acquisition. The [numerical record](calibrated-image-development.json) gives per-scene results, training exclusions, model hashes and the thresholds used to read the curves. For a stronger development check, [refit all stages for each omitted recording](#refit-all-stages-for-each-omitted-recording).

## Apply both fitted models to a new recording

```bash
ra3d infer --model models/image --reranker models/image-context \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --scene-id 42 \
  --output runs/42/image-context --cpu-threads 4 --device cuda:0
```

The cache and training truth are unnecessary for inference. If your event depth origin is known, you can [project the incoming and outgoing paths during inference](event-projection.md#project-while-reranking-image-proposals) using the same line fits. If both models were trained on the new reconstruction range, keep the fitted depth estimates. [Changing the first plane later](depth-alignment.md) requires a separate calibration check. Evaluate a previously untouched recording with [one-to-one event matching](performance.md#evaluation-rules) after deciding on model, score cutoff and tolerances.

## Refit all stages for each omitted recording

For a stricter development comparison, [run the whole image workflow](../examples/cross_validate_images.py) once per omitted recording. This requires **at least four independent training scenes** with complete event truth, paired raw and smoothed tracks and image information. Keep reserve acquisitions marked `validation`. This procedure reads only the training split.

```bash
python examples/cross_validate_images.py --project runs/phase-image.yaml \
  --rerankers motion timing --cpu-threads 4 --device cuda:0 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --output runs/outer-images
```

The two distances are specific to the [calibrated simulation](event-projection.md#choose-the-physical-origin). Omit them and `--blend-xy` for a comparison without projection. Use `--rerankers motion context timing` to include the intermediate motion v2 model as well. The default fits just the timing model alongside the base image detector. Use `--device cpu` if CUDA is unavailable.

For each outer fold, the script builds a new training project that excludes the omitted recording. It refits the 24-input and 77-input screens, selects candidates for image measurements, trains the image ensemble and attention model, generates nested training proposals, then fits the requested event models. Each score cutoff is the first threshold reaching 90% recall in the inner development comparison. An unreachable operating point produces a null cutoff. The script saves `cutoffs.json` **before scoring the omitted recording** and uses exactly the same initial proposals for every reranker. Projection uses the timing model's cutoff.

The output includes the following items.

| File under `runs/outer-images/` | Purpose |
| --- | --- |
| `hold-<scene>/source.json` | Settings and hashes for checking the inputs on resume |
| `hold-<scene>/training.json` | Training scenes and local paths used in this fold |
| `hold-<scene>/inner/folds.json` | Training scene membership for every inner prediction table |
| `hold-<scene>/<method>/run/predictions.parquet` | Final positions and scores for the omitted scene |
| `hold-<scene>/fold.json` | Thresholds, model and prediction hashes, and proposal counts |
| `summary.json` | Pooled AP, best F1, strict 3D AP, per-scene AP and counts at the training cutoffs |

Use `--hold-out 260740` for one fold. Once every training ID has its own fold, run the same command with `--summarize-only` instead. Supply the same project, rerankers and calibration when pooling. The [evaluation protocol](performance.md#evaluation-rules) matches events one to one within each recording. Use `locked` to read the results at the thresholds fixed by training. The pooled curve's `first_at_90` answers how many reviews it took to reach 90% recall when adjusting the threshold after evaluation.

**Plan for repeated work.** Five recordings require five independent deployment models and five sets of inner folds. Each directory keeps its own candidate tables, model checkpoints and predictions. For a long run, `--resume` can reuse completed folds and compatible checkpoints with the same options. Keep the original project, input tables, frame manifests and images unchanged. File hashes for the acquisition configuration do not cover the image pixels. Use a fresh output directory if you edit those inputs or change the code.

To avoid repeated reconstruction, each scene can also provide an `image_bank` path. Supply measurements from the same acquisition and calibration for the union of requested candidates across the folds. Keep one row per vanished track, survivor track and candidate frame. Use identical track observations, diameters and candidate geometry. The selection and score must still be recomputed in each fold. The merge refuses missing selected candidates and ignores unselected rows. For selected rows it also checks any shared `x_um`, `y_um`, `z_um`, `vanished_diameter_um` and `survivor_diameter_um` columns. A bank containing only keys and image features can still load, but gives no way to check geometry. Keep the acquisition and tracking records for each bank. Matching numbers alone cannot verify the image pixels or the optical settings. If coverage is uncertain, leave out the bank and provide the paired images through `acquisition`.

The training subsets overlap across folds. These scores describe development recordings and model selection. For the final comparison, fit the chosen method once on the full development set and apply its frozen settings to separate recordings.

## What do images add after refitting?

**For a review budget of 10,000, combining images with v4 triplets found three more projected contacts and seven fewer strict 3D contacts than combining trajectories with v4.** Both combinations reached 9,000 projected matches after 9,016 reviews. With raw linked tracks already available, the trajectory combination avoids reconstructing collision crops. For smaller review budgets, v4 on its own is also worth checking. At 9,000 reviews it found 8,970 strict matches, compared with 8,936 for trajectory plus v4 and 8,943 for image plus v4.

We omitted each of the five synthetic development recordings (260740–260744) in turn. Each of the 10,000 annotated mergers appears in one omitted recording. The four image methods use the same 138,447 initial proposals across 30,000 frames. Every collision model, including both screens, was fitted without the recording it scored. The [HoloD3 measurements and links](tracking-results.md) were fixed. We checked all 20 inner training splits, the image bank and prediction hashes, and the shared raw observations and annotations.

| Detector | Projected AP | Strict 3D AP | Projected matches in 10,000 reviews | Strict matches in 10,000 reviews |
| --- | ---: | ---: | ---: | ---: |
| Image cascade | 0.93610 | 0.73973 | 8,971 | 7,478 |
| Image + motion scores | 0.94783 | 0.73741 | 9,138 | 7,509 |
| Image + contact timing | 0.96487 | 0.81356 | 9,363 | 8,126 |
| Image + contact timing and projection | 0.96506 | 0.83619 | 9,369 | 8,327 |
| Trajectory + contact timing and projection | 0.96256 | 0.82412 | 9,315 | 8,202 |
| [Triplets v4](triplet-offsets.md) | 0.98455 | 0.96616 | 9,663 | 9,558 |
| Projected trajectory + v4 | 0.99288 | 0.97150 | 9,793 | 9,639 |
| Projected image + v4 | 0.99294 | 0.97088 | 9,796 | 9,632 |

Each budget pools the scores from all five recordings. [Matching](performance.md#evaluation-rules) is one to one inside each recording. The projected gate allows five frames and 350 µm in XY. The strict gate allows two frames, 100 µm in XY and 500 µm in Z. We checked both budgets with a separate sparse bipartite matching implementation. At 10,000 reviews, the four image methods alone miss more than 1,600 strict contacts each. Even reviewing all 138,447 proposals from the projected image model gives only 8,649 strict matches.

**How many reviews at a cutoff chosen during training?** The base image detector returned 10,267 proposals for 9,013 projected matches. Contact timing with projection returned 9,168 for 9,020 matches. The number of unmatched reviews fell from 1,254 to 148. Reusing the timing cutoffs after adding v4 returned 10,059 proposals for 9,811 projected and 9,643 strict matches. Combining scores changes their scale. Tune the cutoff for the chosen combination on separate labeled recordings.

The [measurement record](image-outer.json) contains per-recording cutoffs, pooled review budgets, input hashes and elapsed times. Each image fold took 17.6–21.3 minutes on an RTX 4080 SUPER with four CPU threads while other jobs ran. This covers refitting, inner predictions and scoring with cached image measurements. It excludes building the image bank, measuring particles, linking tracks and fitting v4. All results here are for model development. The small differences between the two combinations need independent evaluation.

### Reproduce the combined comparison

Train [v4 with development folds](triplet-offsets.md#train-and-check-the-model) and run the [outer image comparison](#refit-all-stages-for-each-omitted-recording) with timing and projection. Use the exact project files that produced each set of folds. Both projects need the same raw observations, identity mapping and event annotations.

```bash
python examples/compare_triplets.py --project runs/phase-image.yaml \
  --triplet-project runs/phase-training.yaml --triplets models/triplets-offsets \
  --image-folds runs/outer-images --output runs/image-and-triplets
```

Look in `summary.json` for `metrics.combined` and `combined_at_image_cutoffs`. The latter reuses the per-recording thresholds from timing. If the annotations omit parent diameters, the overall counts remain available and `bins` is null. For a trajectory comparison, use [projected trajectory folds](triplets.md#accuracy-and-speed) with `--projection` in place of `--image-folds`, and the corresponding trajectory project.

### Run the combination on a new recording

Fit the image and timing models on all training recordings. In [the event training command](#train-the-event-model), use `--contact-timing` and `--output models/image-timing`. Provide the optical settings for the new recording and replace the example first plane and event origin with your measured values. The two commands must use the same raw file.

```bash
ra3d infer --model models/image --reranker models/image-timing --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --device cuda:0 --cpu-threads 4 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --output runs/42/image-timing
ra3d infer-triplets --model models/triplets-offsets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --base-run runs/42/image-timing \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output runs/42/image-and-triplets
```

The second command reads the first run's predictions and checks the raw file, recording ID, sampling units and depth calibration. The [triplet action](triplet-offsets.md#read-the-output) indicates whether a child supported the image detection, supplied a corrected position or produced an additional event.
