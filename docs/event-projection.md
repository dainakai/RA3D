# Locate coalescence from the incoming and outgoing paths

A single incorrect depth near contact can move an event by millimetres even when the timing and projected image position look right. If the incoming and outgoing paths agree, RA3D can estimate the contact position from observations farther away in time. This optional step changes only the reported position. It preserves the score, rank, frame, original candidate and all fitted model inputs.

## Choose the physical origin

Use this step **only when the first measurement plane and the zero of the event labels are known**. Supply both as distances from the same camera in µm. The example uses a [model trained on the calibrated HoloD3 tracks](contact-timing.md#fit-a-model-and-score-a-recording). The first reconstructed plane and the front of the simulated volume both lie 74,900 µm from the camera. For other setups use your calibration.

For fractional one-based slice `s` and spacing `d`, the observed depth relative to the desired origin is

```text
z = first_plane + (s − 1) × d − event_origin
```

The trajectory fits start from `s × d`, so the correction **to those fits** is `first_plane − event_origin − d`. In the example it is −100 µm. The learned event position already uses the label convention. RA3D leaves that position in place when the path estimates disagree.

If the model was trained with a different first plane, [check the learned depth offset](depth-alignment.md) first. When that guide calls for a shift, run inference without projection, complete any reranking, run `align-depth` once and pass the aligned table to `project-events` below. The fallback positions must already use the desired label origin. The algorithm cannot infer that origin from unlabeled tracks.

## Estimate the position during inference

Use a trajectory model fitted with coordinate refinement, event context or contact timing (v4–v6). Supply the raw linked trajectories and their smoothed counterparts. The CPU detector can reuse the fitted lines without reading the tracks twice.

```bash
ra3d infer-tracks --model models/phase-timing --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --cpu-threads 4 --output runs/42/projected
```

Omit `--blend-xy` to update depth alone. Omit both plane arguments and `--blend-xy` to retain the fitted positions. In Python, pass `projection=EventProjection(74900, 74900, blend_xy=True)` to [`TrackDetector.predict`](trajectory-only.md#process-several-recordings-without-reloading-weights) or `infer_tracks`. Import the class from `ra3d.event_projection`.

### Project while reranking image proposals

When the image and coordinate models use the same first plane as the acquisition, both `ra3d infer` and `ra3d rerank` accept the two distances and optional XY blending. Use a [motion v2 or v3 model fitted on the same measurements](image-training.md). For example, after training the calibrated image and context models, run the following command.

```bash
ra3d infer --model models/image --reranker models/image-context --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --cpu-threads 4 --device cuda:0 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --output runs/42/projected-image
```

Passing the projection settings during reranking reuses the existing line fits. On 27,525 calibrated image proposals from development scene 260740, the integrated and separate steps produced identical values for both motion v2 and v3. With v3 the median fell from **2.51 s to 1.79 s** over four alternating pairs after warm-up on four CPU threads. The [timings](image-crop-timing.json) cover in-memory reranking and projection, excluding weight loading, image processing and file I/O.

If you already have the original image proposals, you can skip reconstruction and image scoring.

```bash
ra3d rerank --model models/image-context --predictions runs/42/base/predictions.parquet \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --cpu-threads 4 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --output runs/42/projected-reranked.parquet
```

Both commands reuse the motion fits after constructing the classifier inputs. They require a coordinate reranker and raw tracks. They reject a first plane that conflicts with the supplied acquisition. If the old fitted depths require a translation, complete reranking **without** projection, then align the depths and use the saved-table command below.

## Update a saved prediction table

Use this route after an [image-based coordinate correction](image-context.md) with motion v2 or v3, or with a saved v4–v6 trajectory run. Use the original raw observations, the same physical units and the complete refined prediction table for one recording. Do this after all model scoring.

```bash
ra3d project-events --predictions runs/42/timing/predictions.parquet \
  --candidate-tracks runs/42/link/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --output runs/42/projected-events.parquet
```

Read `x_um`, `y_um` and `z_um` for the final position. Compare the corresponding `*_um_before_projection` columns to inspect the original estimate. `projected_z` and `projected_xy` identify which rules were applied. The table also stores the two planes and `projection_spacing_um`. A second projection is rejected. To try different settings start from the unprojected table.

On a deployment run with 30,266 proposals from scene 260740, the two routes gave identical values for all output rows. Both replaced 4,336 depth estimates and blended 3,258 XY positions. This checks implementation agreement on a training recording.

## How the estimate works

1. Fit a robust line for each incoming parent and one for the child on the continuing track. Use frames 3–16 and 6–30 on either side of the first corrected frame. Each fit needs two observations and uses the actual time gaps. Outliers are downweighted separately along each axis.
2. Use the cube of each parent's median diameter as its weight when calculating the incoming center of volume. Extrapolate this center and the child to the **final** estimated frame in each time window. Apply the depth conversion above.
3. Compute the median of the available estimates for each coordinate. For depth, require at least one incoming estimate and one outgoing estimate each within 250 µm of the median. Where supported, use the median depth.
4. With `--blend-xy`, separately require an incoming and an outgoing estimate each within 25 µm of the median XY point. Average the fitted and median XY positions with equal weights. Otherwise keep the fitted XY coordinates.

The [line fits](../src/ra3d/extended_motion.py) assume approximately straight motion within each window. The [agreement rules](../src/ra3d/event_projection.py) can fail if both paths share a bias, a tracker switches identities, or the droplets accelerate sharply. The tolerances and blending fraction were selected on synthetic development data. Inspect their suitability for your frame rate, particle sizes and measurement noise.

Use the calibrated output for a [combined search with triplets](triplets.md#combine-with-a-calibrated-run) to find contacts even when neither parent ID continues.

## Compare on five omitted recordings

First run the [outer validation](phase-training.md#refit-each-stage-for-an-omitted-scene) with `timing-fast`. Then compare the three choices on exactly the same saved proposals.

```bash
python examples/compare_projection.py --project runs/phase-training.yaml \
  --folds runs/outer --recipe timing-fast --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --identity-audit --output runs/outer-projection
```

The script checks the project, model, raw track, event truth and prediction hashes against the completed runs. It writes one projected table per scene and `summary.json`. Omit `--identity-audit` to skip the additional diagnostic that writes `pairs.parquet` using verified identities.

We omitted each of five development scenes in turn, refitted all collision stages on the other four and scored 151,239 proposals against 10,000 prescribed events. [Projected AP](performance.md#evaluation-rules) uses time and XY only. Strict AP additionally constrains depth and tightens the other limits to two frames, 100 µm in XY and 500 µm in Z.

| Position used | Projected AP | Strict AP | Best projected F1 | Reviews at 9,000 matches |
| --- | ---: | ---: | ---: | ---: |
| Fitted | 0.96201 | 0.80423 | 0.93986 | 9,185 |
| Projected Z | 0.96201 | 0.81704 | 0.93986 | 9,185 |
| Projected Z and blended XY | 0.96256 | 0.82412 | 0.94059 | 9,176 |

The last row updated 21,494 depths and 16,605 XY positions. Strict AP rose in all five scenes. Projected AP rose in four and fell from 0.97004 to 0.96989 in scene 260741. Keeping each model's training cutoff fixed left 9,223 proposals for review. Matches rose from 9,023 to 9,029, giving 97.90% precision and 90.29% recall. The lowest scene recall was 88.60%.

### Position errors for the same physical events

We used the [parent and child identity check](contact-timing.md#measure-time-error-on-identical-events) on the original proposals. It retained 8,303 of the 10,000 prescribed events. These are the same proposals before and after projection, including proposals below the review cutoff.

| Error or count | Fitted | Projected Z and blended XY |
| --- | ---: | ---: |
| Median XY distance, µm | 18.00 | 13.41 |
| Mean XY distance, µm | 38.04 | 33.83 |
| Median absolute depth error, µm | 11.34 | 6.78 |
| Mean absolute depth error, µm | 207.21 | 36.29 |
| 90th percentile absolute depth error, µm | 58.01 | 20.69 |
| Depth errors over 500 µm | 217 | 29 |
| Depth errors over 10 mm | 27 | 5 |

The mean depth error is sensitive to a few large errors. Depth improved for 5,176 pairs and worsened for 2,540. XY improved for 5,503 and worsened for 1,798. The diagnostic favors events with reliable tracks. It excludes 1,697 events and does not measure recall. All five scenes contributed to method selection. Verify the method on independent recordings before relying on these gains. The [numerical record](event-projection.json) includes fold hashes, thresholds, support counts, error quantiles and time comparisons.

For a breakdown that includes all 10,000 prescribed collisions, see [recall by smaller parent diameter](recall-by-size.md).
