# Training and inference on your own data

Start with **one complete acquisition at a time**. The collision model compares competing track pairs within a scene and computes scene-wide ranks. Cropping the recording or concatenating unrelated acquisitions changes both. Give each scene a distinct integer `--scene-id` and use a separate output directory. For a tested example with supplied inputs, follow [the first run](getting-started.md).

For a detector that operates on unsmoothed observations and accepts a change of particle ID at contact, see [triplet detection](triplets.md).

## Required inputs by starting point

| Starting point | Prepare | Next action |
| --- | --- | --- |
| Raw holograms | Synchronized images, optical geometry, registration where applicable and particle model weights | [HoloD3 detection](upstream.md) |
| Linked positions in µm or on a different sensor grid | Physical field dimensions, depth reference and frame rate | [Normalize once for the supplied v6 models](physical-tracks.md) |
| Detected particles | HoloD3 run directory with `particles_3d.csv`, frame ledger and pipeline summary, or a compatible measurement table | [Link the particles](upstream.md) |
| A full or compact RA3D link directory | Keep `trajectory3d.parquet` with `ra3d_link.json`. Choose the reference plane for reporting contacts. | [Use `--link-run` to check the table and read the optical settings](upstream.md#use-the-link-directory-for-collision-detection) |
| Raw tracks and both v6 detectors | The triplet detector with its onset classifier and the trajectory detector with its rank reference | [Run `ra3d infer-combined` with in-memory smoothing](combined.md) |
| Unsmoothed trajectories | Track IDs, integer frames, x/y/z and diameter | `ra3d smooth` for the trajectory model or `ra3d infer-triplets` with calibrated triplet weights |
| Smoothed trajectories | The table below, plus acquisition YAML or a matching image-feature bank | `ra3d infer` |
| Prepared features | One complete [92-feature scoring table](features.md#selecting-the-right-columns) with keys, geometry and selection metadata | `ra3d predict` |
| Train a triplet detector | At least three independent recordings, raw tracks, exhaustive event truth and a mapping table | [`ra3d train-triplets`](triplet-motion.md#refit-without-sharing-recordings-between-stages) |
| Train the image-based detector | At least three independent training scenes with complete truth, identity mapping, trajectories and images or image banks | `ra3d prepare-training`, then `ra3d train` |

## Trajectory table and units

Use CSV, CSV.gz or Parquet with one row per observation. A directory of `path_<integer>.csv` files is also accepted. The filename supplies `track_id` in that case. The reader sorts by track ID and frame. The compact Linker column names `xc, yc, slice` are accepted as aliases for `x, y, z`.

| Column | Type / unit | Meaning |
| --- | --- | --- |
| `track_id` | Nonnegative integer | Observed trajectory ID, unique within the scene |
| `frame` | Integer | Frame number used by the image manifest, normally zero based |
| `x`, `y` | Pixels | The reference convention puts the first pixel at 1, with y increasing downward |
| `z` | Slices | The first reconstruction slice is 1. Fractional values are allowed. |
| `diameter_px` | Positive pixels | Equivalent particle diameter |
| `vx`, `vy`, `vz` | Pixels/frame, pixels/frame, slices/frame | Optional. Finite differences are used when absent. |
| `postOutProb` | Probability | Optional Z-GMM outlier probability |

Every `(track_id, frame)` must be unique. Required coordinates and diameters must be finite. Short or gapped tracks are permitted. In the paper pipeline, each track needs at least two observations to participate in screening. The triplet search can use a single observation of a particle. Its motion verifier leaves unsupported velocity estimates missing. The table reader preserves gaps. The [different time windows](features.md#which-observations-enter-a-feature) use observations, frame spans and interpolation in different ways.

### Inspect a recording before inference

Run [inspect_tracks.py](../examples/inspect_tracks.py) on **one unsmoothed file**. It needs no labels, images or fitted weights. To try the command below, generate the [128-frame demo](triplet-demo.md#generate-tracks-and-run-inference) once. For your own recording, give the path to the linked CSV, CSV.gz or Parquet file and use your optical geometry and frame rate.

```bash
python examples/inspect_tracks.py --tracks runs/pair-demo/tracks.csv \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --output runs/pair-demo/input-check.json
```

The command prints JSON, including the input SHA-256. Omit `--output` to print only. If you supply an output path, it must be new. The example uses the same first plane and event origin. Depth in the report is `first_plane_um + (z − 1) × slice_spacing_um − event_origin_um`. Check this range against your measurement volume. Changing only the origin shifts all depths equally and leaves consecutive steps unchanged.

| Check | Demo | [Updated HoloD3](tracking-results.md) on synthetic development recording 260740 |
| --- | ---: | ---: |
| Observations / distinct tracks | 470 / 8 | 1,222,686 / 19,902 |
| Tracks with one observation | 0 | 6,923 |
| Populated frames / empty frame numbers between first and last | 128 / 0 | 6,000 / 0 |
| Gaps within tracks | 0 | 29,946 |
| Pairs one frame apart on the same track | 462 | 1,172,838 |
| Median / 95th percentile absolute Z step | 0 / 0 µm | 6.60 / 54.41 µm |
| Median / 95th percentile relative diameter step | 0 / 0% | 0.46 / 4.66% |
| Adjacent pairs with diameter change over 5 µm | 0 | 50,157 |

Read these as descriptions of the two files. The larger recording contains detections in every frame, yet individual tracks have gaps. One jump from frame 3 to 7 counts as one gap interval. It contributes no consecutive pair. Empty frame numbers tell you when the table has no detections, which can happen even if the camera recorded an image.

* **Check the extremes.** For each step measure, `max_at` gives the track ID and the first of two consecutive frames. In 260740, track 16520 moves by about 99 mm in Z between frames 5207 and 5208. Inspect the two detections and nearby frames before interpreting a change that large as particle motion. A report with no adjacent pairs returns `null` for step distributions.
* **Check the diameter units.** The [triplet search](triplets.md) considers observations at least 20 µm in diameter. The report counts them separately. Across all track sizes, `diameter_by_lag` counts uninterrupted windows of 1, 3, 7 and 11 frame intervals and those with an endpoint difference strictly over 5 µm. Gaps and endings can also trigger a search. These counts do not measure collisions.
* **Check what varies.** The relative step is the absolute difference divided by the mean of the two diameters, expressed as a percentage. Particle changes, linking errors and measurement variation can all contribute. For accuracy, [compare with known particles](tracking-results.md) or [evaluate known contacts](triplet-demo.md#compare-two-matching-rules).

### Choose which tracks define a candidate

The published scoring tables use two versions of **the same linked trajectories**. The raw tracks determine where the search looks and the geometry used by the 24-feature classifier. The smoothed tracks supply the additional trajectory histories and image crop locations. This distinction affects which candidates exist, even if the collision model is unchanged.

| Available tracks | `ra3d infer` arguments |
| --- | --- |
| Original Linker output and its smoothed version | `--candidate-tracks trajectory3d.parquet --tracks smoothedtrajs.parquet` |
| Only a single trusted trajectory table | `--tracks tracks.parquet` for both roles, as in the [short demo](getting-started.md) |

RA3D requires exactly the same `(track_id, frame)` keys in both tables. Row order may differ. A separate tracking run can assign different IDs to the same droplet. If you change the measurements, relink once and smooth that output. Use the same pair of sources for fitting and deployment. For standalone diagnostics, run `ra3d candidates` with the geometry table and `ra3d features` with the smoothed table.

### Convert coordinates once

The reference data use 10 µm/pixel, 100 µm/slice, 4,000 frames/s and 1,024 × 1,024 images. Use the actual instrument values throughout detection, linking and collision analysis. When starting from `ra3d link`, use `trajectory3d.parquet` directly. Its diameters are already in pixels. Check `ra3d_link.json` for the measurement source, frame offset and units before smoothing.

| Quantity | Formula | Example with `z = 3.5` and the reference optics |
| --- | --- | ---: |
| Uncorrected candidate geometry `z_um` | `z × slice_spacing_um` | 350 µm |
| Distance from the first plane | `(z − 1) × slice_spacing_um` | 250 µm |
| Absolute optical propagation distance | `reconstruction_start_um + (z − 1) × slice_spacing_um` | 65,150 µm |

**Transferring pretrained weights.** A different first plane can shift the final estimated depth by millimetres without affecting projected event AP. [Check the plane and the training origin](depth-alignment.md) before interpreting Z.

**Comparing synthetic particle depths.** For the published simulation the [renderer](../src/ra3d/simulation/render.py) places the front of the particle volume 74,900 µm from the primary camera, while reconstruction starts at 64,900 µm. To check physical particle depth against this simulation, compare `64900 + (z − 1) × 100` with `74900 + truth.z_um`, both in µm. Leave the released event tables unchanged when [reproducing the paper](reproduction.md). The coordinate regressors learn offsets to the supplied event truth, and the paper's projected-XY metric does not test depth accuracy.

In the transverse plane, collision geometry uses `x_um = x × pixel_pitch_um` and `y_um = y × pixel_pitch_um`. Thus the first pixel has geometry coordinates (10, 10) µm at the reference pitch. A truth table referenced to a different origin will introduce a systematic offset.

Use `from_physical` for **external** measurements in which `x_um, y_um` are distances from the first pixel and `z_um` is the absolute optical distance. The input needs `track_id, frame, x_um, y_um, z_um, diameter_um`. Set `z_origin_um` to your first-slice position.

```python
from ra3d.config import Units
from ra3d.io import read_table, write_table
from ra3d.tracks import from_physical

units = Units(pixel_pitch_um=10, slice_spacing_um=100, fps=4000, image_size_px=1024)
tracks = from_physical(read_table("measurements.parquet"), units, z_origin_um=64900, xy_origin_px=1)
write_table(tracks, "tracks.parquet")
```

For example, `(x_um, y_um, z_um, diameter_um) = (20, 40, 65150, 70)` becomes `(x, y, z, diameter_px) = (3, 5, 3.5, 7)`. Before the learned coordinate correction, the corresponding collision-geometry position is `(30, 50, 350)` µm. Apply the same origin convention to event truth. For current HoloD3 output the [upstream adapter](upstream.md) handles the particle depth and diameter fields.

## Images and optical calibration

The YAML consumed by `ra3d infer` describes collision image reconstruction. The detector has its [own acquisition format](upstream.md). Keep the optical parameters, frame numbering, camera order and background treatment consistent between them.

Copy [acquisition.yaml](../examples/acquisition.yaml) into `my-scene/` and replace the example values with measurements for your instrument. Paths in the YAML and frame table resolve relative to the YAML's directory.

```yaml
schema_version: 1
frames: frames.csv
units:
  pixel_pitch_um: 10.0
  slice_spacing_um: 100.0
  fps: 4000.0
  image_size_px: 1024
optics:
  mode: dual_phase_retrieval
  wavelength_um: 0.6328
  phase_distance_um: 21450.0
  reconstruction_start_um: 64900.0
  padding_px: 2048
  phase_iterations: 12
  calibration_coefficients: [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
```

Calibration maps each one-based output coordinate to a source position in the secondary image. The first six coefficients specify source x and the next six specify source y. Both use the basis `[1, x, y, x*x, x*y, y*y]`. The sampler rounds to integer pixels and fills out-of-bounds values with the image mean. A text file containing one coefficient per line may replace the list. Use the identity coefficients shown above only for already registered pairs. The paper data use C002 as primary and C001 as secondary. Keep the collision-stage phase retrieval settings separate from detector preprocessing. The paper collision features use 12 iterations and 2,048 px padding.

The [frame table](../examples/frames.csv) matches each frame number to its image paths.

```csv
frame,primary,secondary
0,holograms/primary/000001.png,holograms/secondary/000001.png
1,holograms/primary/000002.png,holograms/secondary/000002.png
```

For paired images with numeric stems, generate this table with the [manifest helper](../examples/make_frame_manifest.py). The command writes `my-scene/frames.csv`. Use an unused output name if you have already prepared a table.

```bash
python examples/make_frame_manifest.py --root my-scene \
  --primary holograms/primary --secondary holograms/secondary \
  --filename-offset 1 --output frames.csv
```

`--filename-offset 1` maps filename `000001.png` to frame 0. Use zero if the stems already equal the trajectory frames. Compare several actual filenames and track times, including frames with no detections. An excerpt can retain its original frame numbers.

Images must be grayscale, square and synchronized. The reference loader converts images to 8-bit grayscale and divides by 255. Prepare intensities and background removal consistently with the particle measurements. The synthetic data supply background-removed images. In `single_gabor` mode, omit secondary paths and registration coefficients. Validate performance separately for that geometry.

## Run a scene and inspect the output

These commands assume the [upstream link step](upstream.md) wrote `my-scene/trajectory3d.parquet`. If you already have smoothed tracks, skip `ra3d smooth` and supply your own trajectory path. For single-table input omit `--candidate-tracks` from the CLI or `candidate_tracks` from the Python call. Use `--device cuda:0` for a compatible GPU on the inference and review commands.

```bash
ra3d download --tier models --output data
ra3d validate-acquisition my-scene/acquisition.yaml
ra3d smooth --tracks my-scene/trajectory3d.parquet \
  --output my-scene/tracks.parquet
ra3d infer --tracks my-scene/tracks.parquet \
  --candidate-tracks my-scene/trajectory3d.parquet \
  --acquisition my-scene/acquisition.yaml --model data/models/paper \
  --scene-id 100 --output runs/my-scene --device cpu
python examples/inspect_run.py runs/my-scene --top 5
ra3d review --run runs/my-scene --device cpu
```

Validation checks manifest structure, unique frame numbers, some optical settings and file existence. Image dimensions are checked when frames are reconstructed. Verify synchronization and registration visually before scaling up. Check the selected smoothing parameters and `fit.converged` in `my-scene/tracks.smoothing.json`.

Check `candidate_track_source` in `run.json`. It reads `separate_input` for a raw geometry table and `feature_tracks` for a single-table run. The file also records scene ID, units, model hash, hashes for file-based trajectory inputs, acquisition path and selection counts. The smoothed input is saved as `tracks.parquet` for review. Retain your original raw tracks separately.

Inference writes the wide pool, the static shortlist, newly computed image features, the full scoring table and the final predictions. The [worked example](getting-started.md#run-the-collision-model) lists the files and expected counts. When the wide pool is empty, intermediate scoring tables are skipped.

### Reuse an image bank or a full table

If a previous run computed the same image windows, `--image-bank` can replace new reconstruction. Keep `--acquisition` when the original images are available so the CLI reads the same units.

```bash
ra3d infer --tracks my-scene/tracks.parquet \
  --candidate-tracks my-scene/trajectory3d.parquet \
  --acquisition my-scene/acquisition.yaml \
  --image-bank runs/my-scene/image_features.parquet \
  --model data/models/paper --scene-id 100 --output runs/bank-replay
```

The bank needs unique candidate keys and all [15 image features](features.md#selecting-the-right-columns) for every newly requested candidate. A change in upstream tracks, optical calibration, frame alignment or reconstruction method invalidates the corresponding image measurements. A different screening or static model may also request rows missing from an old bank. The [completed-image tier](data.md#paper-features-versus-completed-image-features) only covers the scoring union used to create it.

Without `--acquisition`, the CLI uses the reference `Units()` defaults. For a bank without local images and a different instrument, pass your measured units to the Python API. Replace the illustrative values below with the ones that produced the bank.

```python
from ra3d.config import Units
from ra3d.workflow import infer

events = infer(
    "my-scene/tracks.parquet",
    "data/models/paper",
    "runs/bank-only",
    candidate_tracks="my-scene/trajectory3d.parquet",
    image_bank="my-scene/bank.parquet",
    scene_id=100,
    units=Units(pixel_pitch_um=8, slice_spacing_um=80, fps=4000, image_size_px=1024),
)
```

For a prepared scoring table, [`ra3d predict`](getting-started.md#reuse-the-work) bypasses candidate generation and image reconstruction. To evaluate the separate depth-free method, follow the [2D guide](baseline2d.md).

## Prediction and review identity

| Field | Interpretation |
| --- | --- |
| `review_rank` | One-based position in the review queue, best first |
| `score` | Current ranking score. By default this includes relation attention and the penalty for multiple competing modes. With motion reranking it is the event classifier output. |
| `paper_score` | Original ranking score, present after [motion reranking](algorithm.md#optional-motion-reranking) |
| `base_score` | Mean 92-feature classifier output before relation attention |
| `candidate_frame`, `x_um`, `y_um`, `z_um` | Corrected event estimate used for evaluation |
| `candidate_frame_raw`, `x_um_raw`, `y_um_raw`, `z_um_raw` | Original candidate before coordinate correction |
| `candidate_id` | Scene, vanished ID, survivor ID and raw frame, separated by colons |
| `image_enriched` | Whether this candidate received an image budget |

If you opt into the [motion model](performance.md), rerank the **complete** scene before filtering by rank or threshold. It uses the nearby proposals as competitors and needs their internal ranking fields (`_policy_score` and `_lineage_rank`). Keep the complete Parquet output and the original smoothed tracks for this step. The inspection script shows both scores for a reranked inference run.

For a second estimate of event time and XYZ, keep the original linked tracks too. The [context model](image-context.md#read-the-output) stores the initial corrected coordinates under `*_before_refinement` and retains the raw key. Both track inputs must have the same observation keys.

Join annotations using `candidate_id` within the same analysis. Relinking can change track IDs and therefore invalidate those joins across runs. To compare methods with different trajectories, match events to common truth. Ranking scores are uncalibrated. Pick any threshold on independent development acquisitions and freeze it before measuring precision and recall on held-out scenes. A change in sampling rate, density or optics can change the score distribution even after unit conversion.

## Event truth and particle identity

For training, supply **one row per physical collision event**, including events missed by the candidate generator.

| Column | Meaning |
| --- | --- |
| `collision_event_id` | Integer event ID, unique within a scene |
| `frame` | Integer event time in the trajectory time base |
| `x_um`, `y_um`, `z_um` | Finite event position in the geometry convention above |
| `parent1_id`, `parent2_id`, `child_id` | Integer true particle identities before and after coalescence |
| `sampling_component` | Optional sampling stratum, defaults to `custom` |

The identity mapping is a separate table with `frame, observed_track_id, source_particle_id`. Each `(frame, observed_track_id)` must be unique. The [training rule](algorithm.md#learning-from-labeled-events) checks the vanishing particle at its last observed frame and the survivor at the proposed frame. Use `source_particle_id = -1` for unknown identity or omit that observation from the mapping. When all identities are unknown, a file containing only these headers enables the spatial fallback. State this limitation when reporting results.

To annotate manually, inspect independent sequences in full and record events, time, location and particle identities. Exported [review labels](review.md) document the inspected proposals. Unreviewed frames can still contain true collisions, so a sparse review alone cannot establish exhaustive truth or a recall denominator.

## Prepare independent scenes and train

Split by independent acquisition or simulation seed before preparing candidates. Keep neighboring frames from a recording in the same split. Reserve terminal validation scenes throughout feature-policy fitting, normalization, classifier training, relation attention and coordinate correction.

If only trajectories are available, follow [training without images](trajectory-only.md#train-on-your-own-measurements). For the complete image-based model, copy [training-project.yaml](../examples/training-project.yaml). Each scene supplies paths relative to the project file.

```yaml
schema_version: 1
scenes:
  - id: 101
    split: train
    exhaustive_truth: true
    tracks: scene101/tracks.parquet
    candidate_tracks: scene101/trajectory3d.parquet  # optional raw geometry
    acquisition: scene101/acquisition.yaml
    truth: scene101/events.csv
    mapping: scene101/identity.csv
  # Add at least two more independent train scenes.
  # Add one or more independent validation scenes with split: validation.
```

For the two-table workflow add `candidate_tracks` to each scene, pointing to the raw tracks used for candidate generation. Leave that key out to use `tracks` for both roles. If using an image bank, replace `acquisition` with `image_bank` and explicitly supply the `units` mapping. Set `exhaustive_truth: true` only after verifying that annotation covers the whole scene. Each training fold needs positive and negative examples.

```bash
ra3d prepare-training --project my-data/project.yaml \
  --output data/prepared-custom --device cuda:0
ra3d train --prepared data/prepared-custom \
  --output models/custom --device cuda:0
ra3d predict --features data/prepared-custom/validation/scene201/full.parquet \
  --model models/custom --scene-id 201 --output runs/custom-validation.parquet
ra3d evaluate --predictions runs/custom-validation.parquet \
  --truth my-data/scene201/events.csv --output runs/custom-validation-metrics
```

Preparation scores each training scene with screening and static models trained on the other training scenes. Validation preparation uses all training scenes. Model fitting reads only the training scenes listed in `prepared.json`. At least three are required for scene-separated relation training. Preparation and fitting may hold multiple scene tables in memory. The reference deployment fit uses approximately 1.26 million full-feature training rows.

The default fit recomputes out-of-fold base scores. Completed classifier stages are checkpointed, with input hashes and settings checked on restart. Use `--reuse-oof` only for audited scores with identical data, row order and scene exclusions. See [the reproduction guide](reproduction.md) for the nested evaluation protocol.

To adapt the optional motion classifier to these new image proposals, [build scene-excluded predictions and fit the event model](image-training.md). Keep the training checkpoints with the deployment weights until this step finishes.

### Evaluate a held-out recording

The `evaluate` command above uses the paper's `projected-xy` protocol. It needs a truth table with integer `frame` and finite `x_um, y_um` for all events in that scene. The optional `--protocol 3d` adds `z_um` and a 15,000 µm Z gate. Evaluation does not require particle identity labels. Keep each CLI call to one scene. For a pooled evaluation, supply dictionaries keyed by scene ID to [`event_curve`](../src/ra3d/evaluation.py) so matches cannot cross acquisition boundaries.

Check `metrics.json` for event AP, maximum recall and event totals. `pr.parquet` contains thresholds, proposal counts, matched events, precision, recall and F1. The `operating_at_precision_*` entries select a threshold on the evaluated curve. They describe this curve only. Report any performance at a previously selected threshold separately.

## Common problems

| Symptom | What to check |
| --- | --- |
| No proposals | Inspect `wide.parquet`. Both tracks need two observations, the survivor must extend past the vanishing endpoint and the endpoint must be more than 12 frames before the last observed scene frame. Verify pixel and slice scales. |
| Automatic smoothing stops | At least one track needs eight observations for selection. For short test inputs use `--selection fixed`. Check convergence before relying on the result. |
| Missing image or interior gap | Compare the frame table to the camera files and track frame IDs. A requested frame missing inside the acquisition is an error. Out-of-range requests are skipped. |
| Missing image-bank keys | Confirm both track IDs and the raw frame. Recompute any missing requests with the original images and calibration. |
| Model checksum, version or feature-order error | Use the complete matching model directory and its pinned scikit-learn version. Check the [input schema](features.md#selecting-the-right-columns) before rescoring. |
| Interrupted image extraction | Reissue the same command with unchanged inputs. The checkpoint checks the manifest, geometry, tracks and requests. If image bytes changed under the same names, use a fresh run directory. |
| Output or review workspace already exists | Start a fresh run after successful inference. Keep annotations with the original predictions. The reviewer rejects a workspace bound to different predictions. |
