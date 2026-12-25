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

## Apply both fitted models to a new recording

```bash
ra3d infer --model models/image --reranker models/image-context \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --scene-id 42 \
  --output runs/42/image-context --cpu-threads 4 --device cuda:0
```

The cache and training truth are unnecessary for inference. If both models were trained on the new reconstruction range, keep the fitted depth estimates. [Changing the first plane later](depth-alignment.md) requires a separate calibration check. Evaluate a previously untouched recording with [one-to-one event matching](performance.md#evaluation-rules) after deciding on model, score cutoff and tolerances.
