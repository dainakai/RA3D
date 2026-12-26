# Detect a collision when the child gets a new track ID

A tracker may stop both incoming tracks and start a third one after the droplets merge. The **triplet detector** looks for the two parents in an earlier frame and a possible child in a later frame. The child may keep either parent ID or receive a new one.

| What you need | What to run | Additional inputs |
| --- | --- | --- |
| Few reviews at 90% recall in the development data | [Triplets with motion verification](triplet-motion.md) | Verified triplet weights and depth calibration |
| Contact time and position estimated separately from the child observation | [Learned offsets](triplet-offsets.md) | A fitted v4 detector and depth calibration |
| A child that may have moved far since the merger | [Verify delayed observations](triplet-delays.md) | A fitted v6 triplet detector and depth calibration |
| Fast screening from a raw linked table | [Standalone triplets](#run-the-detector) | Triplet weights and depth calibration |
| Fewer repeat detections early in the queue | [Rank nearby contacts after localization](triplet-duplicates.md) | A standalone v4–v6 detector |
| A shorter review list at high recall | [Combined ranking](#combine-with-a-calibrated-run) | A calibrated RA3D prediction directory for the same recording |
| The exact published detector | [Paper reproduction](reproduction.md) | The original measurements and paper weights |

This page describes the **single-stage** triplet model. For the two-stage model, see [how motion verification affected accuracy and contact timing](triplet-motion.md#development-results).

On five synthetic development recordings, combining both detectors reduced unmatched reviews from **176 to 56** at 9,000 matches. Triplets alone had higher strict 3D average precision than the trajectory baseline and took about one fifth of its wall time on a separate timing run. They also required **218 more reviews** to find 9,000 matches. See [accuracy and speed](#accuracy-and-speed) for the different denominators and evaluation limits.

## Identify a fitted model

Check the directory before choosing a command. A name such as `contact-delayed` is just a label. The saved recipe determines what the detector can do. With a trusted model directory from training or export, run

```bash
ra3d inspect-triplets --model models/contact-delayed
```

This loads the weights through the same checks as inference. It reads no tracks, holograms or training files. The command prints one JSON object. In Python, `TripletDetector("models/contact-delayed").summary()` returns the same fields.

| Field | How to use it |
| --- | --- |
| `schema` | Match the version to the [training command and model stages](triplet-robustness.md#choose-a-training-command). Both exported and fitted models use the same schema. |
| `storage` and `model_sha256` | An exported numeric copy and its source fit share the hash of `triplets.json`. Compare it with the hash in the prediction run. |
| `training_recordings` | Check the scene IDs and acquisition units for each group of recordings. Use a fold excluding the target recording when you measure performance on a training scene. |
| `training_calibration` | Check which camera distances defined the first measured plane and the origin of event depth during training. Supply [the actual values for your input](depth-alignment.md) at inference. |
| `lags_frames` | At 4,000 frames/s the four lags of 1, 3, 7 and 11 frames span 0.25 to 2.75 ms. At 2,000 frames/s they span 0.5 to 5.5 ms. Recheck performance when the frame rate changes. |
| `supported_model_options` | These optional switches depend on the fitted model. They do not turn on automatically. |

For example, a v6 model reports 115 triplet inputs, 277 motion inputs, learned offsets, identity scores and delayed verification. It estimates contact time and position on every call. Use [`--blend-velocity`](velocity-blend.md) to adjust XY or [`--suggest-identities`](identity-review.md#find-a-later-observation-of-the-child) to find a later child for review. Only v2 and v3 accept `--refine-position`.

To check that a [proposal rescorer](triplet-rescorer.md) belongs to this specific v6 fit, supply both directories.

```bash
ra3d inspect-triplets --model models/contact-delayed --rescorer models/proposal-rescorer
```

On success `rescorer_sha256` gives the checksum of the extra weights. It is `null` when you omit the rescorer. A supplement trained for the full model fails this check with an omitted-recording fold. Use the matching pair and pass both paths to `infer-triplets`.

To check a [contact onset classifier](triplet-onset.md), append `--onset-model models/onset` to either inspection command. The output includes `onset_sha256` for this second v6 supplement. You can use it with or without the proposal rescorer.

## Run the detector

Install the [Python 3.12 package](../README.md#install). Use the complete model directory from a single fit or its [numeric export](triplet-offsets.md#export-a-small-inference-model). [Train the model](#train-and-validate) if you do not have these files. The published paper weights do not include this classifier.

Use one **unsmoothed** [HoloD3-Linker table](upstream.md#link-and-smooth) with columns `track_id`, `frame`, `x`, `y`, `z` and `diameter_px`. Each track can have at most one row per frame. Supply XY and diameter in pixels and Z in fractional one-based slices. Frame numbers must increase by one per camera interval. If a frame is missing, retain the gap. Smoothing before this step can erase the abrupt size change at contact.

The numbers below describe the calibrated synthetic setup. Substitute your camera geometry and acquisition rate. In this example slice 1 is 74,900 µm from the camera, and the event depth origin is at that same distance.

```bash
ra3d infer-triplets --model models/triplets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/triplets
ra3d review --run runs/42/triplets
```

The output directory contains `predictions.parquet`, `predictions.csv`, `tracks.parquet` and `run.json`. With `--compact` only the Parquet predictions and run record are written. The record includes the raw file hash, model hash, calibration, number of triplets before and after filtering, and time spent in the detector. For movie review pass `--acquisition runs/42/acquisition.yaml` to `ra3d review`.

[Compare review and compact output](review-speed.md) on your own tracks. The comparison reports table sizes and checks that the Parquet predictions match.

For repeated calls in Python, load the weights once.

```python
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.tracks import read_tracks
from ra3d.triplet_model import TripletDetector

detector = TripletDetector("models/triplets")
raw = read_tracks("runs/42/link/trajectory3d.parquet")
events, counts = detector.predict(
    raw,
    scene_id=42,
    calibration=DepthCalibration(74900, 74900),
    units=Units(pixel_pitch_um=10, slice_spacing_um=100, fps=4000, image_size_px=1024),
)
fields = [
    "candidate_frame",
    "parent_frame",
    "small_parent_track_id",
    "large_parent_track_id",
    "child_track_id",
    "score",
]
print(events[fields].head())
```

## Read a proposed event

Both parents were observed at `parent_frame`. The estimated collision time is the observation of the candidate child at `candidate_frame`. For example, A and B at frame 2711 and C at 2722 give a lag of 11 frames. This is a hypothesis about contact. It does not establish that the parents remained separate through frame 2721.

- `small_parent_track_id` and `large_parent_track_id` refer to the two raw tracks ordered by measured diameter at the chosen parent frame. The smaller track ID breaks diameter ties. `child_track_id` identifies the possible merged particle.
- `x_um`, `y_um` and `z_um` come from the child observation. The depth is `first_plane + (slice − 1) × spacing − event_origin`. The output already accounts for the [physical depth origin](depth-alignment.md).
- The review screen shows A and B before the child frame and C from that frame onward. If an ID continues, the same number can have two colors on opposite sides of contact. The candidate movie includes the chosen parent frame even at lag 11. Circles mark actual observations. During a gap the crop can remain centered on an earlier parent or the first child.
- `score` orders the review list. The training procedure changes the frequency of positives and postprocessing suppresses competing hypotheses. Treat the score as a ranking statistic. Set review cutoffs using complete, separate recordings that resemble your measurements.

## Combine with a calibrated run

With both v6 fits and only the raw measurements, [run smoothing and both detectors together](combined.md). The single command uses training ranks, velocity and onset corrections, and a trajectory weight of 0.2. The example below also accepts earlier models and uses the original weight of 1.

Start from the [contact timing model](phase-training.md#fit-a-detector-for-your-tracks) with [position projection](event-projection.md). The first command can be skipped if you already have this run. The second reads the existing predictions and the same raw file. It leaves the original run intact.

```bash
ra3d infer-tracks --model models/phase-timing --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --compact --cpu-threads 4 --output runs/42/trajectory-base
ra3d infer-triplets --model models/triplets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --base-run runs/42/trajectory-base \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output runs/42/combined
ra3d review --run runs/42/combined
```

The commands above use the default units from the first example. Set the same units explicitly in both commands for other cameras. The base run must record the same scene ID, units and raw candidate file hash. Its predictions must carry the same first plane, event origin and slice spacing. Use the original projected run as input each time.

The [combination rule](../src/ra3d/triplet_fusion.py) visits retained children in descending score order. A child with score `q ≥ 0.05` can support the highest-scoring base proposal within five frames, 350 µm in XY and 2,500 µm in Z. Each base proposal accepts at most one child. Further children closest in rank to that same proposal count as covered. By default the rule combines the base score `p` and `q` as `1 − (1 − p)(1 − q)`. The two detectors share measurements, so this expression does not estimate an independent joint probability.

For [v4 and a fixed review budget](triplet-ranking.md), try `--base-weight 0.5` on the second command. This changes the ranking of all base proposals, including those without child support. The table describes the default weight of 1.

To inspect both detectors' locations separately, try [`--keep-alternatives --base-weight 0.2`](alternative-positions.md). That mode retains all proposals and lowers the scores of nearby duplicates. It skips the child support and replacement thresholds described above.

| `triplet_action` | Effect on the output |
| --- | --- |
| `original` | The base event keeps its score, time and location. |
| `supported` | The score changes. The original position and time remain when `q < 0.20`. |
| `localized` | For `q ≥ 0.20`, the score changes and the child supplies time and position. |
| `added` | A child with `q ≥ 0.20` outside every compatible base neighborhood becomes a new event. |

For matched events, the original candidate ID and the original pair of tracks remain available. Columns ending in `_before_triplets` preserve the base estimates. The evidence appears in `triplet_score`, `triplet_frame`, `triplet_x_um`, `triplet_y_um`, `triplet_z_um` and the three track IDs. Newly added events leave the original pair fields empty. Review uses the triplet for localized and added events and the base pair otherwise.

## How the model works

The [search and feature code](../src/ra3d/triplets.py) uses only linked observations. There is no neural image stage or smoothing step in standalone inference.

1. At each possible parent frame, look ahead by **1, 3, 7 and 11 frames**. At 4,000 frames/s this spans 0.25 to 2.75 ms. A pair is eligible if at least one path ends, has a gap or changes diameter by more than 5 µm over that lag. The minimum measured diameter is 20 µm for all three observations.
2. Let `L` be the lag, `R = min(1800, 750 + 140(L − 1))` and `Z = 1800 + 120(L − 1)` in µm. The separation must satisfy `(distance_xy / R)² + (distance_z / Z)² ≤ 1`. XY separation must be at least 5 µm. The projected distance between centers minus the radii must be at most `350 + 120(L − 1)` µm. A spatial index searches only around paths with a possible change. Dense neighborhoods get a complete second query when eight neighbors fill the initial buffer.
3. For diameters `a ≤ b`, predict the merged diameter as `D = (a³ + b³)^(1/3)`. Search for the child near the center weighted by the two parent volumes. The child must lie within 0.85 of the same normalized ellipsoid radius and satisfy `|child / D − 1| < 0.15`. Require a diameter gain of at least 1 µm over the larger parent unless `a < b/2`. These are approximate physical gates for spherical droplets.
4. A [histogram gradient boosting classifier](../src/ra3d/triplet_model.py) scores **115 inputs**. They describe size consistency, separation, growth, displacement from the volume center, frame gaps, track lifetimes, velocity residuals and size changes at the proposed transition. Trajectory IDs are compared for equality and never used as numerical predictors. Velocities use consecutive observations on the same track in µm per frame. Unsupported differences stay missing. The fit uses 150 boosting rounds, learning rate 0.08, at most 15 leaves per tree, at least 20 rows per leaf and L2 regularization 2.0. The [numerical record](triplet-development.json) lists the inputs in order.
5. For the single-stage model, retain scores of at least 0.01, keep the highest score for each child ID and frame, then suppress weaker contacts within five frames, 350 µm in XY and 2,000 µm in Z of a retained contact. A suppressed contact cannot suppress a further one. This can discard distinct nearby collisions in very dense flows.

A child may become visible several frames after contact. The search can then place a true collision late. It also depends on measured diameters and assumes approximate conservation of liquid volume. Check the gates on your own rates, noise levels and particle sizes. The `--fps` argument records the acquisition rate and flags unfamiliar rates. It does not rescale the learned lags. Breakup, bouncing and unresolved multiple mergers require separate evaluation.

## Train and validate

Prepare a [scene project](phase-training.md#prepare-five-development-scenes) with at least three independent training recordings. Use a common calibration for this command. The detector reads `candidate_tracks` when present. Otherwise `tracks` must contain the raw observations. Each training recording requires exhaustive event truth and a mapping table. An empty mapping with headers is accepted when identities are unknown. The [training file format](trajectory-only.md#train-on-your-own-measurements) explains the fields. Rows marked `validation` are excluded from training and from these development folds.

```bash
ra3d train-triplets --project runs/phase-training.yaml --validate \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output models/triplets
```

For each lag, a training candidate must have the exact truth frame and be within 80 µm in XY and 500 µm in Z to qualify as positive. One-to-one assignment favors mapped parent and child identities, then smaller absolute diameter error. Each truth event can contribute at most one positive **per lag**. The five development scenes yielded 28,519 positive triplet rows among 1,017,032 candidates for 10,000 distinct prescribed events.

With `--validate`, the classifier for each recording is fitted only on the other training recordings. The saved `folds/scene*.parquet` tables contain these predictions. The final `triplets.skops` file uses all the training recordings. After generating the [projected trajectory folds](event-projection.md#compare-on-five-omitted-recordings) for the same project, compare the two methods and their combined ranking.

```bash
python examples/compare_triplets.py --project runs/phase-training.yaml \
  --triplets models/triplets --projection runs/outer-projection \
  --output runs/triplet-comparison
```

## Accuracy and speed

The comparison below pools five **development** recordings of 6,000 frames and 2,000 prescribed coalescences each, with calibrated [phase-overlap HoloD3 measurements](tracking-results.md). Every collision fit omitted the recording it scored. We used these recordings to choose the lags, gates and combination rule. They cannot establish accuracy on independent experiments.

| Method | Proposals | Projected AP | Strict 3D AP | Best projected F1 | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contact timing and position projection | 151,239 | 0.96256 | 0.82412 | 0.94059 | 9,176 |
| Triplets only | 16,428 | 0.96699 | 0.93211 | 0.93083 | 9,394 |
| Combined | 151,685 | 0.98614 | 0.94440 | 0.96804 | 9,056 |

Maximum one-to-one matching allows five frames and 350 µm in XY for projected AP. Strict AP allows two frames, 100 µm in XY and 500 µm in Z. The review counts come from the first point reaching the target on each pooled curve. The combined method improved projected AP on all five recordings. It updated 9,175 locations and added 446 proposals.

**Using an unchanged threshold gives a different trade-off.** At each trajectory model's training-only cutoff, combining scores increased matches from 9,029 to 9,655 and unmatched reviews from 194 to 340. Among [765 events with both parents at least 200 µm in diameter](recall-by-size.md), projected matches went from 481 to 690 and strict matches from 235 to 644. These are matched event locations. The matching protocol does not establish particle identity.

For timing only, before the [parallel search update](triplet-motion.md#parallel-search), the all-scene fits processed 1,222,686 raw observations in recording 260740. Each call loaded weights, read the required input tables and wrote a review directory. The combined pipeline generated its own compact trajectory run first. The clock excludes interpreter startup, particle measurement, linking, smoothing, evaluation and temporary directory removal.

| Four CPU threads, Intel Core i7-14700K | Output events | Median of six passes | Range |
| --- | ---: | ---: | ---: |
| Contact timing and position projection | 30,266 | 8.16 s | 8.07–8.32 s |
| Triplets only | 3,289 | 1.52 s | 1.50–1.57 s |
| Combined | 30,358 | 9.56 s | 9.47–9.77 s |

The standalone detector reduced median time by **81.3%**. Combining both detectors increased it by 17.2%. The [benchmark](../examples/benchmark_triplets.py) warms up each method, rotates all six execution orders and checks the prediction CSVs for exact agreement across repeats of each method. The [measurement record](triplet-development.json) includes input hashes, timings, classifier settings and per-recording results.

```bash
python examples/benchmark_triplets.py --scene-id 260740 \
  --tracks runs/260740/smoothed.parquet --candidate-tracks runs/260740/link/trajectory3d.parquet \
  --trajectory models/phase-timing --triplets models/triplets \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --repeats 6 --output runs/triplet-timing.json
```

## Which particles were involved?

To check the three identities separately from location accuracy, use the [identity audit](../examples/audit_triplet_identities.py) on standalone fold predictions. Run this Bash example from the repository root after preparing the five scenes above. Each `--scene` takes the recording ID, predictions, annotated events, observation mapping and an inclusive score threshold. Use the recording's own mapping for the exact raw tracks used in prediction.

```bash
args=()
for scene in 260740 260741 260742 260743 260744
do
  args+=(--scene "$scene" "models/triplets/folds/scene${scene}.parquet"
    "data/labels/train/seed${scene}/collision_events.parquet"
    "runs/${scene}/audit/mapping.parquet" 0.2684199444942487)
done
python examples/audit_triplet_identities.py "${args[@]}" --output runs/triplet-identities
```

The cutoff above reproduces the **development** point at 9,000 projected matches. Choose a cutoff on separate labeled recordings before applying this audit to new data. The script first selects scores at or above the cutoff. It independently matches the selected locations under each criterion, ignoring particle IDs. Only then does it look up the unordered pair at `parent_frame` and the child at `candidate_frame`, using both the observed track ID and the frame. A continuing track can change physical identity.

| Among 9,394 selected proposals | Projected | Strict 3D |
| --- | ---: | ---: |
| Unmatched | 394 | 523 |
| Matched location | 9,000 | 8,871 |
| All three source IDs verified | 8,410 | 8,365 |
| At least one mapping unavailable | 369 | 333 |
| All mappings available, one or more IDs disagree | 221 | 173 |

Of the 221 projected disagreements, 168 had the right parent pair and the wrong child. Among the 394 unmatched proposals, 245 mapped the proposed child to one of the incoming particles. This can happen when a parent remains visible. The mapping alone cannot establish why the detector fired.

The [audit record](triplet-identities.json) also breaks out 475 proposals with a child track ID different from both parents. Of those, 442 matched a projected location and 352 had all three physical IDs verified. These are counts among the proposals. Estimating recall for broken links would require identifying all such cases in the truth independently of the detector.

The command writes one row per selected proposal to `events.parquet` and counts plus file hashes to `summary.json`. Empty mappings require the column headers. Fused results can include trajectory-only events and are outside the scope of this audit.
