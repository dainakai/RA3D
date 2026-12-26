# Detect collisions from trajectories alone

Use `ra3d infer-tracks` when you have measured trajectories and want a ranked review list without loading any holograms. The model runs on a CPU. If CUDA and Triton are available, `--tree-device cuda:0` can [accelerate the two early classifiers](performance.md#score-tree-ensembles-on-a-gpu). The [image-based route](algorithm.md) with motion reranking gives the highest average precision in the synthetic comparison below. Both paths write the event IDs and coordinates used by the review application.

If you have just the raw linked table, [standalone triplet detection](triplets.md#run-the-detector) can skip smoothing. If a new ID often appears at contact, [combine both searches](triplets.md#combine-with-a-calibrated-run) after projecting the event coordinates.

**If collisions are rare, test the cutoff on both a negative control and a labeled recording.** The default trajectory v6 detector flagged 787 proposals in [6,000 simulated frames with no mergers](performance.md#what-happened-with-no-prescribed-mergers). The optional [training ranks](#use-training-ranks-when-collisions-are-rare) reduced that to two at the same cutoff. The triplet and combined detectors each flagged zero at their own development cutoffs.

## Start with a fitted model

For v6 runs comparing different choices of zero along Z, see [how to reduce sensitivity to round-off](physical-tracks.md#reduce-sensitivity-to-round-off-during-inference) with `--stable-depth-features`. If you already have a projected run, [export its events](physical-tracks.md#report-depths-from-another-origin) to keep the original review order exactly.

Install RA3D using the [Python 3.12 instructions](../README.md#install). If you have `trajectory.json` and `trajectory.skops`, put them together in `models/trajectory/`. If you have a [numeric export](#export-a-trajectory-model), keep its three files in that directory instead. To fit a detector from the released development inputs, follow [the training steps](#fit-the-model) below.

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

See the [track schema, origins and gap handling](custom-data.md). The four example calibration values are also the defaults. The default model can search the smoothed table alone when you omit `--candidate-tracks`. This changes the candidate pool. The [extended motion model](#check-for-continued-parent-motion) requires both tables. Track IDs and frame numbers must be shared when supplying both tables. Never mix tracks from two acquisitions in one invocation.

### Inspect the result

- `predictions.parquet` and `predictions.csv` contain one row per proposal. Sort by ascending `review_rank` or descending `score`. The pre-rerank value is `proposal_score`. The `base_score` is the static probability at the selected source row.
- `candidate_frame_raw` and the three `*_um_raw` fields retain the original time and location. The corresponding fields without the suffix are corrected. `candidate_id` uses the raw time and both track IDs, so reordering leaves it stable.
- `tracks.parquet` contains the trajectories for review. `run.json` records units, input sources and hashes, model checksum, stage counts and measured times. `compute_seconds` starts after model and table loading. `elapsed_seconds` includes those reads and writing the prediction and track files.
- Use `ra3d review --run runs/scene42` to inspect the tracks and record decisions. For movie reconstruction, add `--acquisition path/to/acquisition.yaml` at review time. Validate the proposed events before estimating a collision rate.

## Export a trajectory model

Run `ra3d export-track-model` once to make a smaller inference copy of a trajectory model from v1 through v6. An export uses the original fitted trees, feature order and score cutoffs. The example below starts with a [contact timing fit](contact-timing.md#fit-a-model-and-score-a-recording) and uses the [optional native extension](performance.md#speed-up-inference-on-a-cpu) on a recording from the same instrument.

```bash
ra3d export-track-model --model models/phase-timing --output models/timing-numeric
ra3d infer-tracks --model models/timing-numeric --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --tree-device native --cpu-threads 4 --output runs/42/timing-numeric
```

Set the two depth origins for [your optical geometry](event-projection.md). The projection options in this example require a model with coordinate refinement. Omit them for v1 through v3. For the portable CPU path, remove `--tree-device native`. The resulting directory in `runs/42/` is ready for [review](review.md) or for use as `--base-run` when [combining with triplets](triplet-ranking.md#choose-a-weight).

Copy the **entire exported directory** to the analysis computer. Keep the original fit in its own folder and use the same RA3D and scikit-learn versions on both computers.

For repeated predictions, rebuild the optional CPU extension after upgrading RA3D. It accelerates the [search for surviving particles](performance.md#find-nearby-survivors-on-the-cpu), [selection of contact times](performance.md#select-candidate-times-on-the-cpu) and [tree scoring](performance.md#compare-two-native-tree-implementations). An earlier change to tree scoring reduced median prediction time from 3.555 s to 2.975 s on a 6,000-frame recording with the model and tracks already loaded.

In a separate comparison, [sharing the inputs across the time and position regressors](performance.md#reuse-features-for-time-and-position-corrections) reduced the combined time of the two correction stages by 26–35% with the extension. The complete prediction on those two recordings took 1–2% less time. Both CPU options also [use less memory during candidate preparation](track-runtime.md#memory-while-preparing-candidates).

The [trajectory screening benchmark](review-speed.md#timing-the-trajectory-detector-with-training-ranks) shows how to time a complete prediction with training ranks and compares the faster feature calculation on two development recordings.

| File | Contents |
| --- | --- |
| `trajectory.json` | The original training manifest, including the feature names and training settings |
| `trees.safetensors` | Numeric splits, missing-value branches and double-precision estimates for each stage |
| `deployment.json` | The format version and SHA-256 hashes of the other two files |

The [reader](../src/ra3d/trajectory_export.py) checks the files before scoring, including the shapes, split indices and child links of the [numeric trees](../src/ra3d/numeric_trees.py). The exported directory contains no training tables. The original manifest can include scene IDs and training metadata, so inspect it before distributing the model. Verify the source of the files independently of their checksums.

The top-level `model_sha256` in `run.json` still identifies the original fit. The `deployment` section records which copy supplied the trees. See the [measured size, loading time and prediction agreement](performance.md#run-the-trajectory-model-in-parallel).

## Use training ranks when collisions are rare

By default, RA3D ranks static scores within the current recording. There is always a top percentile, even if all candidates are weak. A second option compares each retained candidate with the scores seen in training. Use it when you expect a change in collision frequency and can check the effect on labeled observations from the new conditions.

On a [low-rate synthetic recording](rare-collisions.md), switching to training ranks reduced a queue of 601 proposals to 96 at the same cutoff. The shorter queue contained 498 fewer unmatched proposals and seven fewer projected matches. With the same 100-review budget both rankings recovered 85 projected matches.

Start with a [trajectory fit](contact-timing.md#fit-a-model-and-score-a-recording) trained using `--prepared`. Run the first command once with its original prepared project. You can also use a [numeric copy](#export-a-trajectory-model) of the same model in either command.

```bash
ra3d build-rank-reference --model models/phase-timing --prepared runs/phase-prepared \
  --output models/phase-ranks
ra3d infer-tracks --model models/phase-timing --rank-reference models/phase-ranks \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --scene-id 42 --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --cpu-threads 4 --output runs/42/training-ranks
```

Replace the units and [depth calibration](event-projection.md) with your acquisition settings. The last three projection flags require a coordinate refinement model. Keep `rank.json` with `scores.safetensors` in the reference directory. For repeated inference, use `TrackDetector("models/phase-timing", rank_reference="models/phase-ranks")`. The prepared project stays on the training machine. Omitting the reference restores recording ranks.

### Which scores change?

1. The [builder](../src/ra3d/rank_reference.py) checks the prepared project and the static score files against the model's checksums. Each training recording must have been scored by classifiers fitted on the other training recordings. The builder repeats the fitted model's fast screen when applicable and pools one value per remaining candidate row. Longer or more crowded recordings can contribute more rows.
2. During inference the usual temporal grouping, lineage cap and spatial suppression run first. The same raw proposals survive. For each `base_score`, let *L* count reference values strictly below it and *R* count values at or below it. With *N* reference values, the new percentile is **(L + R + 1) / (2 × (N + 1))**. A tie receives the midpoint and a value outside the reference range stays strictly between zero and one.
3. RA3D applies the same lineage penalty to that percentile, then recalculates motion features, neighboring alternatives, position corrections and the final event score. Proposal IDs stay fixed. Review order, estimated contact positions and even which candidates receive triplet support can change. The score does not estimate the frequency of collisions.

`run.json` records the model and reference checksums and the number of reference scores per training scene under `audit.rank_reference`. A reference belongs to one fitted model, including its numeric export. Rebuild it after retraining. The five-recording v6 reference contains 1,086,692 scores and takes 8.7 MB.

To compare both methods without fitting on the recording you score, first generate the [omitted-scene fits](contact-timing.md#measure-time-error-on-identical-events) with `examples/cross_validate_tracks.py --models timing-fast`. Retain each fold's `prepared` directory. Then run the following command.

```bash
python examples/compare_projection.py --project runs/phase-training.yaml \
  --folds runs/timing-folds --recipe timing-fast --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --compare-rank-reference --output runs/rank-comparison
```

Compare `metrics.blend` and `metrics.blend_training_ranks` in `summary.json`. Both use the same position projection. The example checks the original model, input tables and raw proposals, then builds a separate reference from the training recordings of each fold. See the [measured tradeoffs](performance.md#how-training-ranks-affect-the-review-queue) before transferring a cutoff.

## Process several recordings without reloading weights

For an analysis pipeline, [`TrackDetector`](../src/ra3d/track_model.py) loads and verifies the fitted or exported model once. Call `predict` separately on each recording. It accepts file paths or pandas DataFrames with the [trajectory columns](custom-data.md), validates and sorts both inputs, and returns a prediction DataFrame and run metadata. Track IDs can repeat across recordings. Assign a different integer scene ID to each one so that candidate IDs remain unique.

```python
from pathlib import Path
from ra3d.config import Units
from ra3d.track_model import TrackDetector

detector = TrackDetector("models/phase-context")
units = Units(pixel_pitch_um=10, slice_spacing_um=100, fps=4000, image_size_px=1024)
for scene in (42, 43):
    folder = Path("runs") / str(scene)
    events, report = detector.predict(
        folder / "smoothed.parquet",
        candidate_tracks=folder / "link/trajectory3d.parquet",
        units=units,
        scene_id=scene,
        cpu_threads=4,
    )
    print(scene, report["rows"], report["compute_seconds"])
    print(events[["candidate_id", "candidate_frame", "score"]].head())
```

This example uses the [phase context weights](phase-training.md#fit-a-detector-for-your-tracks). The detector keeps its original weights across calls. Construct another instance after retraining. Each call starts a fresh candidate pool and competition calculation. `predict` writes no files. File inputs are hashed for the report, while the file-hash fields for in-memory tables are null. Its `elapsed_seconds` excludes the initial model load.

### Keep a smaller result on disk

You can [time both output modes](review-speed.md#measure-the-cost-of-saving-a-review) and check the saved table sizes before processing a batch.

Use `--compact` for the complete ranked table in Parquet and `run.json`. This skips copying the input trajectories and writing a second copy of the proposals as CSV. Omit this flag for a self-contained track review directory.

```bash
ra3d infer-tracks --tracks runs/42/smoothed.parquet \
  --candidate-tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --model models/phase-context --compact --output runs/42/ranked
```

The Python file-writing function can also reuse the detector.

```python
from ra3d.track_model import infer_tracks

report = infer_tracks(
    "runs/43/smoothed.parquet",
    detector,
    "runs/43/ranked",
    candidate_tracks="runs/43/link/trajectory3d.parquet",
    units=units,
    scene_id=43,
    compact=True,
)
```

On the 6,000-frame development recording 260740, the in-memory run and the compact file contained exactly the same 30,266 proposals and all 30 columns. The CSV digest from memory also matched a fresh full review run. The compact directory used 4.96 MB, saving the 76.37 MB track copy and 10.90 MB CSV. Actual savings depend on track length and proposal count. This option leaves the screening budget and fitted detector unchanged.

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
2. Rank the static scores by within-scene percentile. For each pair, keep the highest-scoring observation of each temporal mode. A new mode starts when the gap between [successive proposals exceeds ten frames](performance.md#select-candidate-times-on-the-cpu). Retain up to five modes for a disappearing track. Suppress nearby alternatives and apply the [lineage penalty](algorithm.md).
3. Fit four histogram gradient boosting regressors for time and XYZ corrections using only the 77 trajectory features. The targets are residuals relative to assigned truth events. Use the same event weights and displacement limits as the image model. During event-model fitting, estimate the corrections for each scene using regressors trained on all other training scenes.
4. Apply the [60 motion and competition features](features.md#motion-reranker-inputs) to these corrected proposals. They use the trajectory model's own scores and selected pairs. A separate 180-tree classifier ranks proposals by their one-to-one event labels. Finally refit the four regressors using all training scenes.

This route omits the image windows, the 92-feature ensemble and relation attention. It has no image fields to estimate or impute. It still needs the early and late track segments, so it is an offline method. Input truncation and track fragmentation can alter the percentiles, proposal suppression and fitted motions.

For a worked example using the five remeasured synthetic scenes, see [refitting and timing the model on HoloD3 tracks](phase-training.md).

## Check for continued parent motion

An apparent collision can occur when a tracker loses one particle during a close approach. The particle may reappear with a different ID. The optional `--extended-motion` model looks along each parent's extrapolated path and tests whether a volume-conserving merger explains the measured child. It keeps the same candidate generation, position correction and event labels. Only the final event classifier changes.

To use it with the custom project above, supply `candidate_tracks` for **every** training scene. The preparation step saves each validated raw table beside its smoothed counterpart as `candidate_tracks.parquet`. If an older preparation lacks that file, repeat preparation in a fresh directory. The standard and extended fits can share the same new preparation.

```bash
ra3d train-track-model --prepared runs/prepared-tracks --extended-motion --validate \
  --cpu-threads 4 --output models/extended
ra3d infer-tracks --tracks runs/smoothed.parquet \
  --candidate-tracks runs/linking/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --model models/extended --scene-id 42 --cpu-threads 4 --output runs/scene42-extended
```

With the released inputs, use `--paper-root data` in place of `--prepared runs/prepared-tracks`. Inference chooses the feature set from `trajectory.json`. Schema `ra3d.trajectory.v1` uses the original 60 event inputs. Schema `ra3d.trajectory.v2` uses 181. A new fit requires its own operating threshold.

The [feature calculation](../src/ra3d/extended_motion.py) uses the following groups in order.

| Inputs | Source | Interpretation |
| ---: | --- | --- |
| 60 | Smoothed tracks and proposal scores | Motion, ranking and competitors from the standard model |
| 50 | Raw observations from frames −16 to −3 and +3 to +16 | Short-window estimates of position, motion, measurement spread and size change |
| 50 | Raw observations from frames −30 to −6 and +6 to +30 | Longer-window estimates of the same quantities |
| 18 | Other raw tracks at four later times | Possible continuation of either parent |
| 3 | Original proposal | Static score, last frame of the disappearing track minus corrected time, and raw time minus corrected time |

Both fits use the corrected event frame as time zero. They estimate the motion of each parent before the proposed merger and of the continuing track afterwards. The initial slope joins the medians of the early and late halves of a window. A weighted line fit then reduces the influence of outliers separately in each dimension. Its residual scale is three times the median absolute residual plus 4 µm in X and Y or 15 µm in Z. With fewer than two observations, the position and velocity estimates are missing. Gaps retain their actual frame differences.

For spherical particles of equal density, the expected diameter after coalescence is the cube root of the sum of the two cubed diameters. The same cubed diameters supply weights for the expected center and velocity. The model compares these predictions with a child following either parent alone. A positive minimum surface gap means the extrapolated trajectories miss each other. In that case the contact-time feature records the time of closest approach.

For the continuation check, extrapolate each parent using the longer fit to 5, 9, 14 and 21 frames after the later of the corrected event and the disappearing track's last observation. Find the nearest other observation in X, Y, Z and diameter, dividing differences by 45, 45, 230 and 9 µm respectively before taking the Euclidean norm. Exclude both proposal track IDs. For each parent and the nearer of the two, use four distances, their minimum and the count below three. A missing frame or unavailable fit yields a missing distance. A frame containing only excluded IDs receives the cap of 100.

For example, if a candidate is at frame 200 and the disappearing track ends at 202, RA3D searches frames 207, 211, 216 and 223. Suppose the only other particle at frame 207 is 90 µm from the extrapolated parent in X, 230 µm away in Z and identical in Y and diameter. Its normalized distance is √(2² + 1²) ≈ 2.24, so it counts as one possible continuation. A nearby particle can belong to an unrelated track. The classifier considers this evidence together with the other measurements.

RA3D batches the queries for both parents by frame. With the [native CPU extension](performance.md#search-for-a-parent-after-contact), it groups observations and extrapolations by frame, normalizes each observed particle once and returns the minimum distance for each query in its original order. The portable implementation computes the distances directly for up to 65,536 combinations of queries and observations, using at most 512 KiB for the distance matrix. For larger batches it queries a k-d tree for the three nearest neighbors. At most two of those neighbors can belong to the excluded tracks because a track appears at most once per frame.

These windows assume the time scale of the synthetic scenes. Frame rate, physical scale and particle density affect the meaning of the continuation distances. Check the operating point on independent recordings from your apparatus.

## Reduce the cost of the static features

To reduce CPU time during inference, train a new event classifier with `--fast-screen`. You can combine this with either motion model. Reuse the full preparation from the previous section. The example uses both raw and smoothed trajectories.

```bash
ra3d train-track-model --prepared runs/prepared-tracks --extended-motion --fast-screen \
  --validate --cpu-threads 4 --output models/fast
ra3d infer-tracks --tracks runs/smoothed.parquet \
  --candidate-tracks runs/linking/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --model models/fast --scene-id 42 --cpu-threads 4 --output runs/scene42-fast
```

After the usual 24-feature screen, RA3D keeps the union of two sets.

- The highest-scoring 20% of the shortlist, rounded up.
- The highest-scoring row for each ordered pair of tracks in each fixed five-frame interval. For example, frames 0–4 form one interval and 5–9 form the next.

Ties favor the earlier frame, then input order. Retained rows stay in their original order. Keeping a representative for each pair and interval protects lower-scoring encounters from a global cutoff. The 77-feature calculation now runs only on the retained rows. The effect on runtime depends on how many observations share the same pair and interval.

During training the screening classifiers and position corrections still see the original training data. RA3D applies the same selection to cached scores when fitting the event classifier. Within-scene percentiles, competing proposals and the operating threshold can all change. Recheck recall on independent scenes before using the new scores.

The fitted model stores this rule in `trajectory.json` under schema `ra3d.trajectory.v3`. The `extended_motion` field indicates whether raw tracks are required. At inference, compare `audit.shortlist` with `audit.static` in `run.json` to see how many rows reached the 77-feature stage. No inference flag is needed.

## Refine event time and position

The candidate that best identifies a pair can occur a few frames away from physical contact. A fast-moving droplet can travel hundreds of micrometres during that interval. Train with `--refine-events` to estimate a second correction **after** selecting track pairs. This option includes extended motion. It can be combined with `--fast-screen` to reduce the cost of the preceding static stage.

```bash
ra3d train-track-model --prepared runs/phase-prepared --refine-events --fast-screen \
  --validate --cpu-threads 4 --output models/phase-refined
ra3d infer-tracks --tracks runs/42/smoothed.parquet \
  --candidate-tracks runs/42/link/trajectory3d.parquet \
  --model models/phase-refined --cpu-threads 4 --scene-id 42 --output runs/42/refined
```

The example uses the [five-scene preparation](phase-training.md) and the default acquisition units. For another setup pass the correct calibration. This model uses schema `ra3d.trajectory.v4`. Both raw and smoothed tracks are required.

1. The 77-feature offset models supply the initial corrected coordinates. The event model adds 119 inputs to the 181 extended features. Nine describe the remaining history, distance to the image edges and displacement from the raw proposal. Each motion window contributes 55 signed position and velocity terms and estimates of encounter times in XY and XYZ. All 300 inputs are computed at the initial estimate.
2. For [training the coordinate regressors](../src/ra3d/refinement.py), associate each proposal with the closest eligible training event within 14 frames, 1,100 µm in XY and 5,000 µm in depth. These wider training bounds let a regressor learn from misplaced proposals. Distribute weight across proposals for each truth event using the square root of its source score, then reduce the weight of distant associations.
3. Four histogram gradient boosting regressors with 120 iterations each estimate changes to time, X, Y and Z. Limit the second adjustment to 10 frames, 900 µm per lateral axis and 3,000 µm in depth. Round the adjusted time to an integer frame and constrain it to the first and last observed frame of the scene. During training, each scene receives refinements from regressors fitted on other scenes.
4. Recompute the one-to-one classification targets at the refined coordinates using the original five-frame and 350 µm projected-XY tolerances. Fit the event classifier on the 300 inputs, then refit the four additional regressors on all training scenes. Final evaluation keeps the [same matching rules](performance.md#evaluation-rules) as the published detector.

In the prediction table, `candidate_frame_raw` identifies the original source row. `candidate_frame_before_refinement` holds the first corrected time and `candidate_frame` holds the final estimate. The X, Y and Z columns follow the same convention. The additional field `candidate_frame_unclipped` preserves the rounded estimate before the frame-range check. Inspect `audit.clipped_event_times` in `run.json` for the number of times affected. Spatial estimates can extend outside the field of view and should be reviewed near an edge. The pair and `candidate_id` stay fixed through both corrections. Use the final estimates for evaluation and the raw key for tracing the original observation.

See the [development localization study](phase-training.md#how-accurately-are-events-located) for paired error measurements before and after refinement.

If the physical depth origin is known, [compare the incoming and outgoing tracks](event-projection.md) to update the position after scoring. This optional calculation reuses the motion estimates in v4–v6. To try fewer boosting iterations during screening, [prepare a shorter model](phase-training.md#fit-smaller-screening-models).

## Rank corrected events using nearby alternatives

Two proposals for the same collision can come from different pairs of tracks. A short tracking gap can make a parent appear to vanish twice. The option `--event-context` checks the motion **at the refined instant** and compares each proposal with other events in the same scene. It includes `--refine-events` and requires both raw and smoothed tracks. It supports the same optional `--fast-screen` setting.

```bash
ra3d train-track-model --prepared runs/phase-prepared --event-context --fast-screen \
  --validate --cpu-threads 4 --output models/phase-context
ra3d infer-tracks --tracks runs/42/smoothed.parquet \
  --candidate-tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --model models/phase-context --cpu-threads 4 --output runs/42/context
```

Use [the five-scene preparation](phase-training.md) to obtain `runs/phase-prepared`. For new experiments, set the physical units as shown [above](#start-with-a-fitted-model). For an independent refit within the development set, include `context-fast` in the [outer validation command](phase-training.md#refit-each-stage-for-an-omitted-scene).

The four coordinate regressors use the original 300 inputs. After correction, the classifier receives those same inputs and **61 additional features**. No proposal is discarded at this step. Compared with the refined model trained on identical data and with the same screen, only the classifier and ordering change.

* **46 contact checks.** Six values describe the time shift, its magnitude, remaining time to the disappearing track's last observation, XY and depth shifts, and distance to the nearest lateral boundary. Each of the two motion windows contributes 20 more. They measure proximity to the projected child and center of mass, disagreement between the two projections, surface separation and the difference between the refined time and the estimated first contact. Size-normalized values use the sum of parent radii. Incomplete motion fits remain missing.
* **15 comparisons with other proposals.** Each neighborhood supplies the number of competing rows, the highest competing proposal score and static score, and the margin against each maximum. An empty neighborhood has zero competing scores. Scores are taken before final classification, so the calculation is independent of the order in which the classifier visits the rows.

| Neighborhood | Maximum frame difference | Maximum XY distance | Maximum depth difference | Required track overlap |
| --- | ---: | ---: | ---: | --- |
| Close | 3 | 200 µm | 600 µm | None |
| Near | 5 | 350 µm | 1,500 µm | None |
| Related | 9 | 600 µm | 2,200 µm | At least one shared track ID in either role |

All limits are inclusive. An event never counts itself. A nearby candidate can provide evidence for or against a collision. The classifier learns this distinction from complete training scenes. A field with many simultaneous events can have very different competition statistics. Validate the cutoff when event density or acquisition frequency changes.

The [feature implementation](../src/ra3d/event_context.py) uses the same operations during training and inference. The fitted schema is `ra3d.trajectory.v5`. The manifest records the neighborhood limits and separate input counts. To compare events before and after reranking, match by `candidate_id` within a scene. Review ranks may differ.

## Use the observed change on the continuing track

If precise localization matters, fit with [`--contact-timing`](contact-timing.md). This adds evidence from 17 raw frame positions around each original estimate, including changes in diameter and motion. It includes `--event-context` and leaves the classifier at 361 inputs. The coordinate models in `ra3d.trajectory.v6` use 389 inputs. Compare both fits using the [paired event audit](contact-timing.md#measure-time-error-on-identical-events) when verified parent and child IDs are available.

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
