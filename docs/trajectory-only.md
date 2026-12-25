# Detect collisions from trajectories alone

Use `ra3d infer-tracks` when you have measured trajectories and want a ranked review list without loading any holograms. The model runs on a CPU. The [image-based route](algorithm.md) with motion reranking gives the highest average precision in the synthetic comparison below. Both paths write the event IDs and coordinates used by the review application.

## Start with a fitted model

Install RA3D using the [Python 3.12 instructions](../README.md#install). If you have `trajectory.json` and `trajectory.skops`, put them together in `models/trajectory/`. Those two files contain the complete inference model. To fit them from the released development inputs, follow [the training steps](#fit-the-model) below.

For a quick check on the demo tracks, run the following commands. The demo produces 177 wide candidates, 129 static candidates and 12 events with the released-input fit. Its archive includes images for the separate review tutorial. The inference command reads only the trajectory table.

```bash
ra3d download --tier demo --output data --extract
ra3d infer-tracks --tracks data/demo/tracks.parquet --scene-id 260745 \
  --model models/trajectory --cpu-threads 4 --output runs/small
ra3d review --run runs/small
```

For a new experiment, the recommended inputs are the raw linked table from [HoloD3-Linker](upstream.md#link-and-smooth) and the smoothed table made from **exactly the same observations**. Give the scene a distinct integer ID. Replace the example calibration and frame rate with the actual values.

```bash
ra3d infer-tracks --tracks runs/smoothed.parquet \
  --candidate-tracks runs/linking/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --scene-id 42 --model models/trajectory --cpu-threads 4 --output runs/scene42
```

See the [track schema, origins and gap handling](custom-data.md). The four example calibration values are also the defaults. Without `--candidate-tracks`, RA3D searches the smoothed table as well. This changes the candidate pool. Track IDs and frame numbers must be shared when supplying both tables. Never mix tracks from two acquisitions in one invocation.

### Inspect the result

- `predictions.parquet` and `predictions.csv` contain one row per proposal. Sort by ascending `review_rank` or descending `score`. The pre-rerank value is `proposal_score`. The `base_score` is the static probability at the selected source row.
- `candidate_frame_raw` and the three `*_um_raw` fields retain the original time and location. The corresponding fields without the suffix are corrected. `candidate_id` uses the raw time and both track IDs, so reordering leaves it stable.
- `tracks.parquet` contains the trajectories for review. `run.json` records units, input sources and hashes, model checksum, stage counts and measured times. `compute_seconds` starts after model and table loading. `elapsed_seconds` includes those reads and writing the prediction and track files.
- Use `ra3d review --run runs/scene42` to inspect the tracks and record decisions. For movie reconstruction, add `--acquisition path/to/acquisition.yaml` at review time. Validate the proposed events before estimating a collision rate.

## Fit the model

Use the public deployment trees and the five development sequences, 260740 to 260744. The `features` tier also contains tables used only by the full model. Use `--plan` to inspect transfer sizes. Neither holograms nor a CUDA device are needed.

```bash
ra3d download --tier models --output data
ra3d download --tier features --tier tracking --tier labels --split train --output data
ra3d train-track-model --paper-root data --output models/trajectory --cpu-threads 4 --validate
```

The optional `--validate` flag adds a development comparison to `trajectory.json`. Keep each fit in a fresh directory. Fit the models once and reuse the resulting files across compatible scenes. The published trees, trajectory-only weights and [motion reranker for image-based proposals](performance.md#train-and-use-the-optional-model) have different input distributions and file schemas. Never interchange their weights or thresholds.

## Train on your own measurements

Use the [custom project schema](custom-data.md#prepare-independent-scenes-and-train) with at least three independent training scenes. Each training scene needs exhaustive event truth, an identity mapping (or a header-only mapping if unavailable), and compatible trajectories. Use explicit units in place of `acquisition` or `image_bank` when you want to train without access to any images.

```yaml
schema_version: 1
scenes:
  - id: 101
    split: train
    exhaustive_truth: true
    tracks: scene101/smoothed.parquet
    candidate_tracks: scene101/trajectory3d.parquet
    truth: scene101/events.csv
    mapping: scene101/identity.csv
    units: {pixel_pitch_um: 10, slice_spacing_um: 100, fps: 4000, image_size_px: 1024}
  # Include at least two more independent train scenes.
```

```bash
ra3d prepare-training --trajectory-only --project my-data/project.yaml \
  --cpu-threads 4 --output runs/prepared-tracks
ra3d train-track-model --prepared runs/prepared-tracks --validate \
  --cpu-threads 4 --output models/my-tracks
```

In this mode RA3D fits both screening classifiers from your training scenes. For each preparation fold, the 24-feature and 77-feature classifiers exclude the scene they score. `prepared.json` records each fold, calibration and input counts. The final training command checks those exclusions, fits the residuals and event classifier, and refits both screening classifiers on the complete training set. It needs no published model files. Each fold needs both classes, and the coordinate models need positive training examples in every scene.

A scene declared as `validation` is omitted from trajectory preparation and fitting. Run `infer-tracks` on its two tables separately with the correct calibration and evaluate the resulting proposals against its event truth. The `--validate` option estimates performance within the training set using cached scores. It does not open the held-out recordings. Keep validation scenes separate when comparing different detector, tracking or smoothing settings.

## How the model works

1. Use the [24-feature screen](features.md) to keep the geometric gate plus the top 40% outside it. Compute the 77 static trajectory features for these candidates. With `--paper-root`, both screening classifiers come from the released 3D deployment model. With `--prepared`, both are refitted on your training set.
2. Rank the static scores by within-scene percentile. For each pair, keep a representative of each temporal mode, with a new mode after a gap greater than ten frames. Retain up to five modes for a disappearing track. Suppress nearby alternatives and apply the [lineage penalty](algorithm.md).
3. Fit four histogram gradient boosting regressors for time and XYZ corrections using only the 77 trajectory features. The targets are residuals relative to assigned truth events. Use the same event weights and displacement limits as the image model. During event-model fitting, estimate the corrections for each scene using regressors trained on the other four.
4. Apply the [60 motion and competition features](features.md#motion-reranker-inputs) to these corrected proposals. They use the trajectory model's own scores and selected pairs. A separate 180-tree classifier ranks proposals by their one-to-one event labels. Finally refit the four regressors using all five development scenes.

This route omits the image windows, the 92-feature ensemble and relation attention. It has no image fields to estimate or impute. It still needs the early and late track segments, so it is an offline method. Input truncation and track fragmentation can alter the percentiles, proposal suppression and fitted motions.

## Evaluate a complete held-out scene

After fixing the model, use the validation split for evaluation only.

```bash
ra3d download --tier tracking --tier labels --split validation --output data
ra3d infer-tracks --tracks data/tracking/validation/seed260745/smoothedtrajs.parquet \
  --candidate-tracks data/tracking/validation/seed260745/trajectory3d.parquet \
  --model models/trajectory --scene-id 260745 --cpu-threads 4 --output runs/test-tracks
ra3d evaluate --predictions runs/test-tracks/predictions.parquet \
  --truth data/labels/validation/seed260745/collision_events.parquet \
  --output runs/test-tracks/metrics
```

In one four-thread run on a Core i7-14700K, processing the two published tracking tables took **22.84 seconds**, including loading and saving. The in-memory computation took 12.87 seconds. The 6,000-frame scene yielded 785,704 wide candidates, 566,261 static candidates and 29,127 event proposals. The time excludes image acquisition, particle detection, track linking, smoothing and training. Other processes used the same host. This is a single measurement. The [scoring-only benchmark](performance.md#scoring-an-existing-feature-table) starts from a later stage and cannot serve as a denominator for a speedup.

| Ranking on synthetic scene 260745 | Event AP | Maximum F1 | Precision at 90% recall | Unmatched at 90% recall |
| --- | ---: | ---: | ---: | ---: |
| Published 3D | 0.91713 | 0.87793 | 76.60% | 550 |
| Trajectories only | 0.92371 | 0.88989 | 77.09% | 535 |
| Published 3D with motion reranking | 0.93209 | 0.90103 | 84.19% | 338 |

Each 90% point is the first threshold retaining 1,800 correct one-to-one matches out of 2,000 truth events. At a separate cutoff fixed on development (0.0960688093), the trajectory model retained 2,413 proposals with 1,815 matches, giving 75.22% precision and 90.75% recall. Its pooled development AP was 0.91850 with the event model fitted on four scenes at a time. That development comparison is conditional on the released static scores. Earlier fits overlap across folds. Only the terminal scene was excluded from all training.

These results use the released synthetic tracks. The [matching protocol and limitations](performance.md#evaluation-rules) apply to every row. An acquisition with different particle sizes, motion, density, optics or particle tracking may require a new threshold or a new model. [Recorded scores and timings](performance.json) include the training input hashes.
