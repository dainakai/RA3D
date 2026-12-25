# Refine collisions after image-based detection

Use this option when the **time and location of contact** matter and both the original linked tracks and the smoothed tracks are available. A candidate pair can be correct even when the first estimate misses the contact instant by several frames. RA3D can use the incoming and outgoing motion to move that estimate, then compare the corrected event with nearby alternatives.

| Inputs available | Model to use | Effect on a complete image-based prediction table |
| --- | --- | --- |
| Smoothed tracks | [Motion v1](performance.md#train-and-use-the-optional-model) | Change scores and review order only |
| Raw and smoothed tracks with the same observations | Motion v2 on this page | Adjust time and XYZ, then change scores and review order |
| Raw and smoothed tracks with a measurable change at contact | [Motion v3](contact-timing.md#use-image-evidence-as-well) | Add transition evidence to the four regressors before reranking |
| Only the candidate table and its original image model | [Published cascade](algorithm.md) | Keep the original estimates and ranking |

If you want to skip image-based detection altogether, use the [trajectory-only detector](trajectory-only.md). Its weights are trained on a different set of proposals.

For a new collection of labeled scenes, [refit the full image cascade and event model](image-training.md) on matching, scene-excluded proposals.

## Fit once using released measurements

Use a [source installation](../README.md#install). The selected training tiers contain about 4.01 GB in the [pinned dataset revision](../src/ra3d/config/release.json). The training command reads 30 files and needs no holograms or GPU. Adding `--validate` reports development results before the final fit.

```bash
ra3d download --tier predictions --tier tracking --tier labels --tier features \
  --tier scores --split train --output data
ra3d train-reranker --paper-root data --event-context --validate \
  --cpu-threads 4 --output models/image-context
```

Keep `reranker.skops` and `reranker.json` together. The manifest contains the schema `ra3d.motion.v2`, training hashes, feature order and settings. The published image model stays in its own directory. A v1 model can still be loaded by the same commands.

## Use on a new scene

The two trajectory files must share every `track_id` and `frame` key. Use the same acquisition calibration for the two stages. See [input preparation](custom-data.md#choose-which-tracks-define-a-candidate) and the [HoloD3 measurement guide](upstream.md). The short image demo ships only smoothed tracks and supports v1.

```bash
ra3d download --tier models --output data
ra3d infer --scene-id 42 --tracks runs/42/smoothed.parquet \
  --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --model data/models/paper \
  --reranker models/image-context --output runs/42/refined
```

If you already ran `infer` or `predict` **without a reranker**, use the original complete Parquet output to skip reconstruction, feature extraction and the original classifiers.

```bash
ra3d rerank --predictions runs/42/original/predictions.parquet \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --acquisition runs/42/acquisition.yaml --model models/image-context \
  --output runs/42/refined.parquet
```

Supply all proposals for exactly one scene before filtering. The internal columns include `base_score`, `_policy_score`, `_lineage_rank`, `vanished_end_frame` and the raw time and coordinates. A historical release prediction file on its own lacks several of these columns. For those data, use the complete `paper92.parquet` with [`ra3d predict`](getting-started.md#reuse-the-work) to create a new deployment prediction table. Deployment scores on training scenes cannot substitute for the out-of-fold scores used to measure development accuracy.

### Read the output

| Field | Interpretation |
| --- | --- |
| `candidate_id` and `candidate_frame_raw` | Original pair and frame used for the source lookup |
| `candidate_frame_before_refinement` | First corrected frame from the 92-feature model |
| `candidate_frame_unclipped` | Second corrected frame, rounded before enforcing the observed range |
| `candidate_frame` | Final frame, limited to the first and last observed frame of the scene |
| `x_um_raw`, `x_um_before_refinement`, `x_um` | Source, initial and final X estimates in µm. Y and Z follow the same convention. |
| `paper_score`, `score` and `review_rank` | Original score, new classifier output and new one-based review position |

Both entry points keep the original proposal IDs. For example, a key ending in `:5266` still traces the feature row at frame 5266 if the estimated contact moves to 5268. Review edge cases with `candidate_frame_unclipped != candidate_frame`. Thresholds should be set anew on representative annotated scenes.

## How the additional model works

1. The training reader recovers the selected `paper92` rows using `_source_index`. It checks both track IDs, the raw frame and the last observation of the vanishing track. It reads the mean held-out ensemble score from `outer_seedNNNNNN.npy`. During inference the cascade already provides these fields.
2. Compute 300 motion inputs at the first corrected time. These cover [smoothed motion](features.md#motion-reranker-inputs), [two fits to the raw observations and possible continuations](trajectory-only.md#check-for-continued-parent-motion), and signed offsets and contact times. The source score here comes from the 92-feature ensemble.
3. Fit four separate coordinate regressions. Each training scene receives corrections fitted on the other four. The second adjustment is bounded by ±10 frames, ±900 µm along X and Y individually and ±3,000 µm in depth. The [target construction and weighting](trajectory-only.md#refine-event-time-and-position) are shared with the trajectory detector.
4. At the refined position, add [46 consistency checks and 15 competitor features](trajectory-only.md#rank-corrected-events-using-nearby-alternatives). Recompute one-to-one training labels in paper-score order. Fit the same [180-tree classifier](algorithm.md#optional-motion-reranking) with all 361 inputs. Refit the four regressors on all five training scenes for deployment.

The [implementation](../src/ra3d/rerank.py) reuses motion measurements across the two steps. It never requests a new image crop for the adjusted location.

When the first plane differs from the one used in training, [check the final depth origin](depth-alignment.md) after reranking.

To reduce position errors using the original observations, [project the incoming and outgoing paths](event-projection.md#update-a-saved-prediction-table) after any depth alignment. This option requires motion v2 or v3.

## Development evidence

These are **model-selection results on released tracks and fixed image proposals**. They cover 129,861 proposals and 10,000 prescribed coalescences in synthetic scenes 260740–260744. The evaluated scene is omitted from fitting its own coordinate regressors and final classifier. Other scenes can have intermediate models trained with that scene. There is no independent refit of the entire image cascade here. No measurements from the updated HoloD3 branch enter this table.

| Stage | Projected AP | Best F1 | Maximum recall | Strict 3D AP | Reviewed for 9,000 matches | Unmatched in that list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published proposals | 0.91105 | 0.87887 | 96.29% | 0.60294 | 12,560 | 3,560 |
| Refined coordinates, original order | 0.92311 | 0.88495 | 97.12% | 0.69420 | 11,672 | 2,672 |
| Refined coordinates and context ranking | **0.94323** | **0.91692** | **97.12%** | **0.69782** | **9,761** | **761** |

The position adjustment brings 83 more events within the projected matching window by the end of the queue. Most of the strict 3D AP gain also comes from that adjustment. The last classifier changes which proposals reach the reviewer first. The [score-only v1 model](performance.md#training-and-model-selection) reached projected AP 0.92470 on the same development inputs.

Projected matching allows ±5 frames and 350 µm in XY. The strict diagnostic requires ±2 frames, 100 µm in XY and 500 µm in depth. Each cutoff includes ties and each accepted proposal can match at most one truth event. Review counts use the first pooled threshold reaching 90% recall. They describe the development curve. A fixed threshold on a new recording can yield a different recall.

See the [numeric results, per-scene AP and input hashes](image-context.json). The fitted metadata stores the same comparison under `development_conditional_on_released_proposals`. For tests on independent scenes follow the [evaluation protocol](performance.md#evaluation-rules).
