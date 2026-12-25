# Estimate the instant of coalescence from the continuing track

A tracker can carry one parent's identifier through a merger. In the frames before contact, that track usually follows the incoming parent. Later, it follows the child. The change in position, velocity and diameter gives RA3D a second way to estimate when contact occurred. This matters for a fast droplet that travels an appreciable fraction of its diameter in a single frame.

Choose `--contact-timing` when fitting a model if you have **raw and smoothed tracks with matching observation keys**. It includes the [event context model](trajectory-only.md#rank-corrected-events-using-nearby-alternatives). The option changes the fitted coordinate estimates and can change the order of the review list. Existing models keep their own feature definitions. The published paper cascade runs unchanged.

## Fit a model and score a recording

For a trajectory-only run, first [prepare the five HoloD3 recordings](phase-training.md#prepare-five-development-scenes) or [prepare your own labeled scenes](trajectory-only.md#train-on-your-own-measurements). For the released tracks you can instead use [the training tiers](trajectory-only.md) and replace `--prepared runs/phase-prepared` with `--paper-root data`.

```bash
ra3d train-track-model --prepared runs/phase-prepared --contact-timing \
  --fast-screen --validate --cpu-threads 4 --output models/phase-timing
ra3d infer-tracks --model models/phase-timing --scene-id 42 \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/timing
```

Replace the four calibration values with your acquisition settings. Keep the fitted `trajectory.json` and `trajectory.skops` together or [export a smaller inference copy](trajectory-only.md#export-a-trajectory-model). At inference the manifest selects the correct recipe. Sort by `review_rank`, starting at 1. Use the following fields to inspect each correction.

| Estimate | Time | Position |
| --- | --- | --- |
| Selected candidate | `candidate_frame_raw` | `x_um_raw`, `y_um_raw`, `z_um_raw` |
| After the first regression | `candidate_frame_before_refinement` | `x_um_before_refinement`, `y_um_before_refinement`, `z_um_before_refinement` |
| Final estimate | `candidate_frame` | `x_um`, `y_um`, `z_um` |

The time columns are frame numbers. Divide differences by the frame rate for elapsed seconds. The second regression limits the change to ten frames, rounds to a frame and clips to the observed recording range. Inspect `candidate_frame_unclipped` to identify boundary cases. A change in the first reconstruction plane needs a separate [depth calibration check](depth-alignment.md).

### Use image evidence as well

For the released image cascade, download the [image reranker training tiers](image-context.md#fit-once-using-released-measurements) and fit a separate event model.

```bash
ra3d train-reranker --paper-root data --contact-timing --validate \
  --cpu-threads 4 --output models/image-timing
ra3d infer --model data/models/paper --reranker models/image-timing \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --scene-id 42 --output runs/42/image-timing
```

Download the `models` tier for inference. For a new image fit, use [the scene-excluded proposals](image-training.md#generate-scene-excluded-proposals) and replace `--paper-root data` in the training command with `--prepared runs/image-data --image-folds runs/image-folds`. Pass the corresponding image model to `infer`. The trajectory model and image reranker are trained on different proposals and have separate weights.

## How the estimate works

The [timing features](../src/ra3d/contact_timing.py) reuse the robust fits to raw parent and child observations at offsets 3–16 and 6–30 frames on each side of the first corrected time. For each span the algorithm does the following.

1. Use signed parent separation and volume fraction to recover the incoming position of the continuing parent. Project this line and the fitted child line through the 17 frame offsets from −8 to +8. Match each measured position and diameter by track ID and exact frame.
2. Compare the observed track with each projection. The residuals are XY distance, absolute depth error and absolute diameter change. Divide each by its corresponding scale below and use `log(1 + residual²)`. The joint cost adds XY to half the depth cost and half the diameter cost.
3. Consider each first-child offset from −7 to +8. Moving one observation from the child side to the parent side changes the cost by the incoming cost minus the outgoing cost, clipped to ±5. A missing sample contributes zero. The cumulative sum gives relative costs for all 16 possible splits.
4. Weight each split by `exp(minimum cost − split cost)` and normalize across splits. Retain the mean, spread, largest weight, improvement over the better endpoint per observed sample, minimum-cost split and improvement over a split at zero. Compute these six summaries for XY, depth, diameter and the joint cost. The weights express relative support under the chosen loss. They have no probability calibration.

Here `p` denotes pixel pitch, `h` the slice spacing and `d` the fitted incoming diameter of the continuing parent, all in micrometres.

| Residual | Scale |
| --- | --- |
| XY | Larger of 0.35 p and 0.05 d |
| Depth | Larger of 0.5 h and 0.5 d |
| Diameter | Larger of 0.25 p and 0.06 d |

A gap leaves the competing splits equally supported inside that gap. With fewer than three usable samples the split summaries remain missing. The algorithm records observation counts, proximity and the nearest observed times on either side. Sentinel offsets ±99 mark a missing side. If tracking switches identity or spans a long gap, inspect the original trajectories before accepting a proposed merger.

The four regressors for time, X, Y and Z receive 389 inputs. These comprise 300 signed motion inputs, 13 shared observation and proximity descriptors and 38 values per fit span. Each span supplies 24 split summaries, two bracketing offsets, four average costs or cost differences, six projected center and child offsets and two differences from geometric contact time. The classifier still uses 361 inputs, including 61 checks computed **after** correction. The fitted schemas are `ra3d.trajectory.v6` and `ra3d.motion.v3`.

## Development comparisons

Each pair of fits below starts from identical proposals for the same five synthetic scenes, 260740–260744, with 10,000 prescribed events in total. The context and timing columns in each cell use the same matching rule. Projected AP uses ±5 frames and 350 µm in XY. Strict AP uses ±2 frames, 100 µm in XY and 500 µm in depth. Both use maximum one-to-one matching within each scene.

| Proposal source | Rows | Projected AP, context → timing | Strict AP, context → timing | Reviews for 9,000 projected matches |
| --- | ---: | ---: | ---: | ---: |
| Updated HoloD3 tracks with fast screening | 151,233 | 0.96012 → 0.96236 | 0.79004 → 0.80442 | 9,192 → 9,173 |
| Released tracks with fast screening | 144,412 | 0.93881 → 0.94098 | 0.67777 → 0.68936 | 10,244 → 10,133 |
| Released image proposals | 129,861 | 0.94323 → 0.94554 | 0.69782 → 0.70193 | 9,761 → 9,675 |

These are conditional development measurements from `--validate`. The regression and classification folds each omit the scene being scored at their own stage. Intermediate inputs come from overlapping training sets. We also used the five scenes to choose the model. Review counts come from sweeping the score on each comparison set. For a deployable cutoff, fix the threshold on training data and measure it on separate recordings. The [outer validation procedure](phase-training.md#refit-each-stage-for-an-omitted-scene) refits every collision stage for each omitted recording.

On the updated tracks, adding the 89 features only to the classifier gave projected AP 0.96009. Adding them to both regression and classification gave 0.96241 and strict AP 0.80403. Using them only in regression retained the same review count, slightly higher strict AP and the smaller classifier. The [measurement record](contact-timing.json) includes the other feature subsets, thresholds, hashes and per-scene results. The extra inputs took 0.31–0.33 s per scene with a prebuilt track index in a single development pass on an Intel Core i7-14700K. This timer excludes fitting the lines and running the models.

### Measure time error on identical events

To isolate timing, we selected one proposal per verified merger **before inspecting either final location or score**. We required two mapped observations for each parent in the 12 preceding frames and two for the child on the continuing track in the 12 frames starting at contact. The raw proposal had to be within 14 frames. We dropped ambiguous assignments and kept the highest original proposal score per event, breaking ties by candidate ID.

On the updated tracks, 8,309 of 10,000 development events met these conditions. Mean absolute time error fell from 0.634 to 0.514 frames, or from 159 to 129 µs at 4,000 frames/s. The number on the exact frame rose from 4,869 to 5,533. Time error decreased for 1,553 events, stayed unchanged for 6,104 and increased for 652. The median XY error fell from 19.07 to 18.04 µm. The 90th percentile of absolute depth error increased from 56.98 to 58.54 µm. The selection favors well-tracked events and excludes 1,691 events, so this audit cannot establish recall.

To run the same diagnostic on your own omitted scene, use a pair of models that share original proposals. The workflow below generates **new outer-fold results**. Its refitted intermediates differ from the conditional comparison above.

```bash
python examples/cross_validate_tracks.py --project runs/phase-training.yaml \
  --models context-fast timing-fast --cpu-threads 4 --output runs/timing-folds
fold=runs/timing-folds/hold-260740
python examples/audit_contact_timing.py \
  --reference "$fold/context-fast/run/predictions.parquet" \
  --alternative "$fold/timing-fast/run/predictions.parquet" \
  --truth data/labels/train/seed260740/collision_events.parquet \
  --mapping runs/260740/audit/mapping.parquet --output runs/timing-audit-260740.json
```

The [audit script](../examples/audit_contact_timing.py) checks the original proposals and one-to-one track mapping. In an experiment without verified particle identities, use the [event evaluation protocol](performance.md#evaluation-rules) and describe the limitations of the available truth.

After refitting every stage for each omitted scene, 8,303 events had sufficient identity evidence. Mean absolute error fell from 0.627 to 0.508 frames. Exact-frame estimates increased from 4,911 to 5,552. Time error improved for 1,548 pairs and worsened for 657. The median depth error rose from 11.08 to 11.34 µm. A separate [position estimate](event-projection.md) lowered it to 6.78 µm while preserving every fitted time and score. See `timing_comparison` in the [outer validation record](event-projection.json).
