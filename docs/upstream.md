# HoloD3 detection and trajectory linking

HoloD3 measures particles in each hologram. HoloD3-Linker assigns the same track ID to observations it associates across frames. RA3D smooths these tracks, proposes collisions and scores the candidates. If you already have tracks, start with the [trajectory schema](custom-data.md). If you have a HoloD3 run directory, skip to [linking](#link-and-smooth).

## Choose a measurement path

For a new optical setup, [check the wavelength, sample-plane pitch and reconstruction interval](optical-settings.md) for particle measurement. After linking, [convert the resulting coordinates](physical-tracks.md#start-from-a-link-directory-or-indexed-table) before applying the supplied track models.

| Use case | Detection | Linking |
| --- | --- | --- |
| New dual-camera acquisition, standard grid and phase models installed | `--phase-overlap` | `--estimates rim` |
| Different pitch, wavelength, dimensions or reconstruction interval | `--phase-overlap` selects the experimental scaled search | `--estimates rim`, then [normalize](physical-tracks.md) |
| Compare several grids using a common search and projection algorithm | `--phase-overlap-scaled` on every recording, including the reference | `--estimates rim` |
| New acquisition, use available models | Omit phase switches | `--estimates auto` (default) |
| Isolate the effect of rim correction on the same detections | Run once with `--phase-overlap` | Compare `rim` with `original` in separate directories, with identical depth repair |
| Historical upstream settings | Original HoloD3 checkout and `--no-phase-overlap` | `--estimates paper` |
| Reproduce the published collision AP | Use the released predictions or features | Follow [reproduction](reproduction.md) |

Before linking a new sequence, use [`check-measurements`](measurement-consistency.md) to compare both estimates on identical short paths. This check needs one measurement directory and no reference labels.

Updating the particle measurements, interpolation, or track splitting changes the candidate population. Evaluate a new pipeline on independent scenes before reporting its collision accuracy. A lower particle depth error alone cannot establish an improvement in event AP.

## Install the two environments

Start at the RA3D checkout with the RA3D Python 3.12 environment activated. The tracking extra installs [HoloD3-Linker 0.2.0](https://github.com/dainakai/HoloD3-Linker/tree/633c18204ffd41b368379568072a0c4f363a791f). Use a separate checkout for [HoloD3 at the tested revision](https://github.com/dainakai/HoloD3/tree/06da6e5b8734916fa1de33aa7973030c49e1679a). This revision includes the acquisition-pitch correction and the experimental scaled phase model. For exact reproduction of the [earlier input comparison](validation-inputs.md), use [the recorded HoloD3 revision](https://github.com/dainakai/HoloD3/tree/f5d48dc3ef457b28c0d4bcca1442203bdc337b45) instead.

```bash
python -m pip install -e ".[tracking]"
git clone https://github.com/dainakai/HoloD3.git data/upstream/holod3
H=data/upstream/holod3
git -C "$H" checkout 06da6e5b8734916fa1de33aa7973030c49e1679a
(cd "$H" && uv sync --frozen)
ra3d download --tier holod3-models --output data
"$H/.venv/bin/holod3" verify
```

The download installs the original four measurement checkpoints, including YOLO. The separate `models` tier supplies the downstream **collision** models. The public four-file download is enough to use `--no-phase-overlap`. For the latest phase model, install the five files listed below from a trusted source in `$H/models/experimental/phase-overlap/`. The [HoloD3 release](https://github.com/dainakai/HoloD3/releases/tag/v0.3.0) requires a separate local installation of these checkpoints. Verify them against the [reference manifest](https://github.com/dainakai/HoloD3/blob/06da6e5b8734916fa1de33aa7973030c49e1679a/models/production/manifest.json).

| Stage | Required files |
| --- | --- |
| Compare depths and refine the axial estimate | `complex-mixed16.pt`, `axial-mixed16.pt` |
| Estimate area and compare alternative focal planes | `area-phase.pt`, `pair-overlap.json` |
| Correct depth and diameter near the particle rim | `rim-large.pt` |

```bash
"$H/.venv/bin/holod3" verify --detector yolo --phase-overlap
```

`--holod3-python` takes a path to an interpreter. Omit it when HoloD3 and RA3D share an environment. The examples use POSIX paths. On Windows use the corresponding executables under `.venv/Scripts/`.

## Detect particles from your images

Before starting a long run, [check the scan against the intended volume](optical-settings.md#check-the-scan-before-loading-images) with `ra3d inspect-optics`. It reads the HoloD3 YAML. The separate `ra3d validate-acquisition` command checks the RA3D frame table and image geometry for the paper pipeline.

HoloD3 reads [directories of synchronized images](../examples/holod3-acquisition.yaml) and pairs them by stem. RA3D reads [an acquisition YAML](../examples/acquisition.yaml) pointing to [a frame CSV](../examples/frames.csv). Describe the same image transforms, registration, pitch, slice spacing, optical origin and camera separation in both. Set the optics from the measurement. The example uses the collision simulation's optical geometry. The HoloD3 example uses the frozen particle measurement settings of `phase_retrieval_iterations: 3` and `fft_padding_side: 1536`. The separate RA3D acquisition keeps 12 iterations and 2,048 px for collision crops.

For a functional check with the included HoloD3 images and the five phase files, run the following from the RA3D checkout. The six images have supplied minimum intensity projections (MinIPs). This check exercises detection and measurement without timing MinIP reconstruction.

```bash
H=data/upstream/holod3
ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
  --acquisition "$H/data/demo/experimental/acquisition.yaml" \
  --output runs/measurement --phase-overlap --device cpu --limit 6
```

For a new acquisition, replace the YAML and choose a new output directory. Add `--plan` to inspect HoloD3's command before running. `--limit 0` processes the whole sequence. Use `--device cuda:0` to run on a GPU. Omit `frames.minip` to reconstruct the MinIPs. A full portable 1,024-plane scan on CPU can be slow.

- **Automatic selection.** With no phase switch, HoloD3 selects `phase-overlap-i56` for supported dual-camera acquisitions with positive phase retrieval iterations and installed weights. Otherwise the adapter uses the original models with Torch backends. Single Gabor defaults to the original models. Explicit `--depth-primary-weights`, `--depth-fallback-weights` or `--diameter-weights` also select the original models.
- **Require phase overlap.** `--phase-overlap` uses the i56 preset on the reference grid of 1,024 × 1,024 pixels, 1,024 planes, 10 µm/px, 100 µm/plane and 0.6328 µm wavelength. On other grids it requests HoloD3's [scaled phase model](https://github.com/dainakai/HoloD3/blob/06da6e5b8734916fa1de33aa7973030c49e1679a/docs/optical-scaling.md). This path is experimental and requires all five phase files. Single-camera Gabor uses weights trained on two views.
- **Hold the estimator fixed.** `--phase-overlap-scaled` selects the scaled model even on the reference grid. It projects directly when the acquisition supplies no MinIP. This makes a controlled change in pitch or wavelength easier to interpret. A supplied MinIP bypasses projection. Check its calibration separately.
- **Original estimator.** `--no-phase-overlap` pins `portable-torch`. The original RA3D checkout used [HoloD3 bdd7cf0](https://github.com/dainakai/HoloD3/tree/bdd7cf0d1ce57a86e7e9205b493ecd5fdc04bc50). Use this checkout for historical measurements. The newer checkout corrects diameter scaling at non-reference pitches even when phase overlap is off.
- **Detector choice.** YOLO is the default. `--detector center` or `--detector rfdetr` selects a different MinIP detector and requires its [own checkpoint](https://github.com/dainakai/HoloD3/blob/06da6e5b8734916fa1de33aa7973030c49e1679a/models/README.md). RF-DETR also requires HoloD3's `rfdetr` extra. Override the chosen detector with `--detector-weights PATH`. Only load trusted files.

Inspect `pipeline_summary.json` for the detector, model hashes, `optics`, `performance_options.rim_correction` and the projection step. The 56-tap method requires CUDA and a supported grid including 1,536 px padding. It can fall back to direct reconstruction. In the `prepare_model_minip_images` entry of `pipeline_summary.json` under `steps`, look for `summary.projection_method` and `summary.interpolation_fallback` to check what ran. Keep the later RA3D collision image reconstruction at 12 phase iterations and 2,048 px padding for the paper recipe. Its role differs from detector preprocessing.

## Link and smooth

```bash
ra3d link --particles runs/measurement --output runs/linking --estimates rim
ra3d smooth --tracks runs/linking/trajectory3d.parquet \
  --output runs/smoothed.parquet --selection fixed
```

Use `--selection fixed` for this six-frame demonstration. The automatic smoothing search needs trajectories with at least eight measurements. For longer sequences omit this option to select the parameters automatically. For [collision inference](custom-data.md), pass the smoothed table as `--tracks` and the corresponding unsmoothed `trajectory3d.parquet` as `--candidate-tracks` when using raw geometry for screening. Both tables must describe the same observations.

The linker accepts a directory containing `particles_3d.csv`, a CSV, or a Parquet file. Passing a directory also checks the file names and detection counts against `frame_stats.csv` when present. Missing detections preserve gaps in the recorded frame numbers. No missing particle observations are fabricated.

### Save linked observations without the per-track CSV files

If the next step is RA3D inference, smoothing or the tracking audit, use `--compact` to skip the two wide CSV exports and the directory of individual trajectory files. Keep the original HoloD3 measurement table. The compact run saves a small mapping back to its rows.

```bash
ra3d link --particles runs/measurement --estimates rim --depth-repair split \
  --compact --output runs/linked-compact
ra3d smooth --tracks runs/linked-compact/trajectory3d.parquet \
  --output runs/compact-smoothed.parquet --selection fixed
```

For triplet detection, [check the raw linked tracks](custom-data.md#inspect-a-recording-before-inference) and use them directly. Both modes run the same pinned Linker, including its input conversions, assignment and depth repair. Compact mode keeps the columns needed at each step. It drops the physical calibration columns only after Linker has resolved the pitch, diameter and depth. A separate process writes the compact results. Allow temporary space for two CSV files in the output's parent directory. Use the default mode if downstream software needs `trajectory3d/path_*.csv`, `tracks_with_diam_depth.csv` or the full Linker report.

For the second temporary file, compact mode uses Arrow for ordinary decimal coordinates. It falls back to the original pandas formatting for values such as very small fractions, signed zeros and whole-number float columns, because a change in notation can affect Linker's CSV reader. The historical `--estimates paper` path keeps the original input columns and conversions.

| Compact output | How to use it |
| --- | --- |
| `trajectory3d.parquet` | Pass this sorted table to `infer-triplets`, `smooth` or the tracking audit. |
| `row_map.parquet` | Join the trajectories on `track_id` and `frame` to recover the source `row_id`. If absent in the source, Linker assigns consecutive row numbers from zero before sorting. With splitting enabled, `linker_parent_track_id` identifies the track before repair. |
| `tracks_summary.csv`, `depth3d_link_diagnostics.json` | Check track lengths, frame coverage and association diagnostics. The optional `depth_link_cuts.csv` records cuts in audit and split modes. |
| `ra3d_link.json`, `compact_link_summary.json` | Verify calibration, measurement and table hashes, options, row counts and track counts. For a frame offset, the map uses the shifted frame number and the original row ID. |

### Keep the tracking distances fixed in micrometres

The Linker places a distance limit on each possible continuation of a track. Some limits and the search for global motion use fixed pixel counts. For example, a 24-pixel startup gate spans 120 µm at 5 µm/px and 480 µm at 20 µm/px. Converting the tracks after association cannot reconnect a pair that the tracker already rejected.

For a comparison at a common physical scale, use the optional `--physical-gates` with `--compact`. Give the pixel pitch and slice spacing in the measurement metadata or on the command line. Continue with [normalization before smoothing](physical-tracks.md). Replace the acquisition rate and event origin with those from your recording.

```bash
ra3d link --particles runs/measurement --estimates rim --depth-repair split \
  --compact --physical-gates --output runs/linked-physical
ra3d normalize-tracks --link-run runs/linked-physical --event-origin-um 74900 \
  --fps 4000 --output runs/normalized
```

Internally the option uses units of 10 µm for box centers and dimensions, segmentation centers, diameters and depth. The same distances govern global flow, online matching, gap recovery, stitching and depth repair. At 10 µm/px the association input is unchanged. The exported trajectory still contains **sensor pixels and fractional slices**. The link receipt records the working scale as `association_unit_um` and keeps the camera pitch separately. The option is incompatible with paper linking. It does not rescale time, estimate a new flow direction or compensate for lost detections.

We re-expressed the same 413,460 measured detections from 2,048 frames of synthetic development recording 260740 before linking. The only changes were pixel and slice units. Physical positions, box dimensions, diameters, frame rate, width (10.24 mm) and depth interval (0–102.3 mm) were held fixed. The reference measurement used [scaled HoloD3](optical-settings.md) at 632.8 nm with 10 µm pixels, rim correction and direct MinIP. Both linking modes used depth splitting. We normalized every output before scoring with models fitted to 260741–44.

| Pitch and slice spacing | Linked tracks | Rows with a different predecessor | Retained pairs at 100 frames | Ranked contacts | Combined contacts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 and 50 µm, sensor gates | 10,127 | 10,916 | 177,076 | 424 | 427 |
| 8 and 100 µm, sensor gates | 5,739 | 3,372 | 181,011 | 431 | 432 |
| 10 and 100 µm, sensor gates | 5,280 | 0 | 181,536 | 430 | 429 |
| 20 and 150 µm, sensor gates | 4,311 | 6,273 | 182,324 | 429 | 431 |
| Each of the four encodings, physical gates | 5,280 | 0 | 181,536 | 430 | 429 |

Each predecessor is the previous measured row on that track, including across gaps. The baseline is the 10 µm encoding. Of 198,826 same-particle pairs 100 frames apart, 189,347 had both endpoints detected using an 80 µm XY gate. Retention requires a common track ID at those endpoints. Contact counts use 444 reviews for the 444 labeled events in frames 32–2015, with one-to-one matching within two frames, 100 µm in XY and 500 µm in Z.

The four physical runs gave identical row-to-track assignments and recovered the same sets of contacts. At 8 µm the native sensor gates found three additional combined matches in this test. Use physical gates for a reproducible length scale and compare both settings on labeled recordings before choosing one for accuracy. [Counts, checksums and paired changes](association-units.json) cover this coordinate check alone. Changing the camera can also change which particles are detected.

### Time and storage for linking

On two 6,000-frame synthetic development recordings, compact output reduced the saved bytes by **96%** and the total linking time by **30–32%**. The raw trajectories, track summaries and depth cuts were byte-identical between modes. The compact row map matched the corresponding columns of the full export on every row.

| Recording | Observations | Tracks | Full → compact files | Full → compact output (MB) | Full → compact time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260740 | 1,222,686 | 19,902 | 19,910 → 7 | 1,062.52 → 41.81 | 234.37 → 159.85 |
| 260748 | 1,217,482 | 12,394 | 12,402 → 7 | 1,053.93 → 40.91 | 214.47 → 150.38 |

The [individual measurements and checksums](link-output-speed.json) cover one run per mode per recording on an Intel Core i7-14700K with four pinned CPU cores. Compact ran first on 260740 and second on 260748. The clock covered the entire `ra3d link` invocation, including startup, measurement loading, association, depth repair and output. Particle detection, smoothing and collision inference are separate. File sizes sum the final regular files in decimal MB, excluding temporary storage. Cache and filesystem conditions can change the timings.

To repeat the comparison, run the command above with `--estimates rim --depth-repair split` on a full measurement directory, then repeat without `--compact` in another empty directory. Measure from command launch to exit and compare `trajectory_sha256` in both link records. The benchmark used RA3D `d9df9ba` and Linker `633c182`. Newer link records also include the first plane when available.

### Temporary storage and preparation time

We also compared two versions of **compact mode** on the [8 µm measurement](optical-benchmark.md#how-many-mergers-did-we-recover) with physical tracking distances. Both versions linked 419,962 observations from 2,048 frames into 6,497 tracks. The newer version passed fewer columns between stages and used the faster decimal writer described above.

| Quantity | Earlier compact mode | Updated compact mode |
| --- | ---: | ---: |
| Temporary CSVs, total MB | 317.99 | 194.32 |
| Read, validate and prepare input, median seconds | 28.25 | 8.83 |
| Entire Python `link()` call, median seconds | 161.41 | 133.92 |

The two temporary files shrank by **38.9%**. Preparation ended when the Linker subprocess started. Three runs per version took 26.51–29.53 s and 8.64–9.22 s to reach that point. The complete calls took 136.64–174.07 s and 133.53–169.45 s. Those ranges overlap. Other optical experiments were active on the same disk, so the full times include variable storage delays. The measurements exclude Python startup and particle detection. They are separate from the full versus compact comparison above.

To check the change with the same measurement directory, use `link --compact --physical-gates --estimates rim --depth-repair split` in both revisions. The [run order, checksums and timings](compact-input-timing.json) identify the inputs and outputs. The trajectories, observation map, summary and depth-cut files matched byte for byte at 8, 10 and 12.8 µm pitch. Together these three development inputs contain 2,041,932 observations. At 12.8 µm the new temporary files occupied 550.62 MB for 1,208,510 observations. Allow extra space for the output, the original measurements and any concurrent runs.

### Use the link directory for collision detection

The examples below use a square reference grid. For a different grid, use [the normalized path](physical-tracks.md#start-from-a-link-directory-or-indexed-table). New link receipts retain the image size, plane count and wavelength when supplied. `normalize-tracks` uses the recorded dimensions, sample spacing and first plane to derive the observed field. Rectangular recordings need this conversion before scoring.

With [both fitted v6 models](combined.md#check-the-four-model-directories), `ra3d infer-combined` [runs the two detectors directly from this directory](combined.md#start-with-a-linked-recording). It also handles smoothing. The examples below run each detector separately.

Use `--link-run` with either output mode. RA3D reads `ra3d_link.json` and checks the SHA-256 of `trajectory3d.parquet` in that directory. You can move those two files together. The original measurement path can be offline. The check detects a swapped or changed table. Verify the optical settings independently against your acquisition.

For a full recording with a [fitted v6 triplet model and onset classifier](triplet-duplicates.md), run the following. Here the contact positions are reported relative to a plane 74,900 µm from the camera. Replace that value, the frame rate and the image size with your settings.

```bash
ra3d infer-triplets --link-run runs/42/link --scene-id 42 \
  --model models/contact-delayed --onset-model models/onset \
  --event-origin-um 74900 --fps 4000 --image-size-px 1024 \
  --blend-velocity --downrank-duplicates --output runs/42/ranked
```

For a [trajectory model with training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare), supply the smoothed table separately. Here `--link-run` supplies the raw observations used to propose contacts. Omit both `--event-origin-um` and `--blend-xy` to leave projection off.

```bash
ra3d infer-tracks --tracks runs/42/smoothed.parquet --link-run runs/42/link \
  --model models/phase-timing --rank-reference models/phase-ranks \
  --scene-id 42 --event-origin-um 74900 --blend-xy --fps 4000 --image-size-px 1024 \
  --output runs/42/training-ranks
```

The link record carries the resolved pixel pitch and slice spacing. When HoloD3 supplies `optics.reconstruction_start_um`, RA3D also saves it as `measurement_first_plane_um`. A conflicting command-line value stops the run. The **event origin** remains a separate choice. For example, with a 64,900 µm first plane, 100 µm spacing and a 74,900 µm event origin, slice 101 lies at event depth zero. Choosing the first plane as the event origin would shift the reported depth by 10 mm.

If an older record lacks the first plane, add `--measurement-first-plane-um` for triplets or projected trajectories. If it lacks the trajectory checksum or sampling, check the original files and use the [manual input flags](triplet-duplicates.md#run-it). Keep the `run.json` alongside the predictions to record the resolved units, calibration and track checksums.

### Select measurements before linking

| `--estimates` | Depth exported as `z` in trajectories | Diameter used for trajectories |
| --- | --- | --- |
| `auto` | Use `rim` when the correction columns exist, otherwise `original` | Same selection as depth |
| `rim` | `1 + rim_z_um / slice_spacing_um` | `rim_diameter_um / pixel_pitch_um` |
| `original` | `slice_refined` when available, otherwise `slice` | Positive `final_diameter_um / pixel_pitch_um`, else `diameter_px` |
| `paper` | Input `slice` unchanged | Original Linker conversion, depth repair disabled |

The corrected pair must be complete and finite, with nonnegative depth and positive diameter. `auto` rejects an incomplete pair. HoloD3 already copies the original estimates when `rim_applied` is false. Keep those rows. `original` on a phase run still uses the refined focus estimate. To compare the two complete estimators, run detection separately with and without phase overlap.

**Depth conventions.** HoloD3's `rim_z_um` is relative to the first plane. RA3D passes this value to Linker for association and converts it to a one-based fractional slice for smoothing. For example, 530 µm relative depth and 100 µm spacing yield slice 6.3. The optical depth is the first-plane distance plus 530 µm. RA3D's historical collision geometry uses `6.3 × 100 = 630 µm` for that position. Never put the absolute `rim_depth_um` into the slice field. Some historical RA3D detections already use the collision geometry convention for `z_um`, so `paper` retains the supplied slice. See [trajectory units and truth coordinates](custom-data.md#trajectory-table-and-units).

**Comparing to simulated particles.** The [renderer](../src/ra3d/simulation/render.py) places the volume front 74,900 µm from C002. The historical RA3D reconstruction starts at 64,900 µm and ends at 167,200 µm. For a physical depth error compare `64,900 + (slice − 1) × 100` to `74,900 + truth.z_um`, or compare `rim_depth_um` directly with the latter. Truth particles more than 92,300 µm behind the front lie outside this reconstruction range. Report their contribution separately if you analyze depth errors. Changing the reconstruction start to 74,900 µm changes the benchmark inputs and requires regenerating downstream features.

**Pitch and spacing.** Explicit `--pixel-pitch-um` and `--slice-spacing-um` override adjacent `pipeline_summary.json` optics. Without a pitch, the Linker attempts to infer it from physical and segmented XY, then falls back to 10 µm/px. Missing spacing defaults to 100 µm/plane. Specify both for a standalone table acquired at different sampling. Current HoloD3 has already converted learned diameters to the acquisition pitch. Divide once to obtain pixels. Do not apply another pitch correction.

**IDs and frame alignment.** HoloD3 input `track_id` identifies a single detection. The Linker replaces it with a temporal identity. Use `row_id` to trace measurements back to the source. Keep the two identity namespaces separate from simulated truth IDs. `frame` is the time coordinate. The code preserves the source frame numbers and can add `--frame-offset N` when a clip was numbered from zero. Check the filename association against RA3D's frame CSV. When files are contiguous, numeric and start at `000001` for frame 0, run the manifest helper.

```bash
python examples/make_frame_manifest.py --root my-scene \
  --primary holograms/primary --secondary holograms/secondary \
  --filename-offset 1 --output frames.csv
ra3d validate-acquisition my-scene/acquisition.yaml
```

**Tracking and repair.** Fixed-lag association uses segmented XY (falling back to the bounding box), box area, and a Z tie-breaker with weight 0.10, margin 0.04, penalty 0.10 and cap 1.0. The [depth repair](https://github.com/dainakai/HoloD3-Linker/blob/633c18204ffd41b368379568072a0c4f363a791f/docs/depth-repair.md) step looks for persistent discontinuities. The default `split` assigns separate IDs to accepted segments, which can change the number of apparent terminations. Choose `--depth-repair audit` to record proposed cuts without editing IDs or `off` for the pre-repair behavior. `--estimates paper` requires `off`, matching the [historical Linker](https://github.com/dainakai/HoloD3-Linker/tree/fbe935a5d7fcd6b0c04ad0b2b2b9786c23f08cdf).

Inspect `ra3d_link.json` for the original input hash, unit sources, estimate columns, offsets, depth repair and counts. `holod3_link_summary.json` reports Linker's parameters and may reference a temporary adapted input. `tracks_with_diam_depth.csv` retains the row IDs and selected measurements. RA3D reads it once to produce `trajectory3d.parquet`, avoiding a separate read for every path CSV. Keep the original HoloD3 table for comparisons. Outside paper mode, the adapter passes only the identifiers and measurement fields needed for linking. Join by `row_id` to recover checkpoint identifiers and other per-particle metadata. Write each variant to a fresh directory.

## Compare particle and track accuracy

The [five-scene comparison](tracking-results.md) reports paired position and diameter errors, identity retention and a controlled experiment on depth repair. The [development audit](../examples/audit_tracking.py) compares a new HoloD3 run with the released raw tracks in one of scenes 260740–260744. It uses particle truth only. Event AP requires a separate [collision evaluation](performance.md#evaluation-rules).

To repeat a full scene, install the phase-overlap files and the tracking extra as described above. Download the two small input tiers for the audit, then the paired holograms only if you need to run detection again. A single scene has 6,000 image pairs.

```bash
ra3d download --tier tracking --tier labels --scene 260740 --output data
ra3d download --tier holograms --scene 260740 --extract --output data
```

Copy [the HoloD3 template](../examples/holod3-acquisition.yaml) to `data/holograms/train/seed260740/holod3.yaml`. Set `name` to `ra3d-260740` and the two frame directories to `primary` and `secondary`, relative to that YAML. The released first plane is 64,900 µm. To compare a reconstruction aligned to the simulated volume front, use `optics.reconstruction_start_um: 74900` and fresh measurement, linking and audit directories. Use the same first plane for any later collision crops. The two configurations measure the same holograms over different depth intervals.

```bash
H=data/upstream/holod3
ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
  --acquisition data/holograms/train/seed260740/holod3.yaml \
  --phase-overlap --device cuda:0 --limit 0 --output runs/260740/phase
ra3d link --particles runs/260740/phase --estimates rim --depth-repair split \
  --output runs/260740/link
python examples/audit_tracking.py --data data --scene 260740 \
  --run runs/260740/phase --link runs/260740/link --output runs/260740/audit
```

The audit checks the detector summary against the linking run, compares file numbers and per-frame counts, and verifies the trajectory checksum if the adapter recorded it. It checks 200 in-volume truth particles per frame. For each pipeline separately, it finds a maximum one-to-one assignment in XY within eight pixels and then minimizes the sum of distances. Depth, diameter and track identity play no role in that assignment. A close projected encounter may still swap two assignments. Repeat with `--xy-gate-px 4` or `12` and a fresh output directory to test sensitivity.

Read `tracking.json` as follows.

| Field | Meaning |
| --- | --- |
| `methods.frozen`, `methods.phase` | Published tracks and newly linked phase measurements. Check `depth_source`, `diameter_source` and `depth_repair` for the selected settings. |
| `common` | Errors on truth observations independently matched by both pipelines. Compare the two means on this support. |
| `common_in_shared_z_range`, `common_outside_shared_z_range` | The same observations divided by whether their true optical depth lies inside both reconstruction intervals. |
| `coverage`, `in_volume_precision` | Matched observations divided by all in-volume truth observations or all detections, respectively. Real rendered particles can also be outside the benchmark volume. |
| `adjacent_links.recall` | Correct links divided by all adjacent same-particle pairs in truth, including missed detections. |
| `adjacent_links.association_recall` | Correct links divided by truth pairs with both endpoints matched in that pipeline. |
| `endpoint_pairs.100.recall` | Fraction of same-particle truth pairs exactly 100 frames apart assigned to the same track at both endpoints. An intermediate gap or identity switch can be hidden by this metric. |
| `common_association_recall` | Same-ID fraction on endpoint pairs matched in both pipelines. This helps separate localization coverage from identity retention. |

The development audit also writes `mapping.parquet` for the new run. Use it as the `mapping` input to [trajectory training](trajectory-only.md#train-on-your-own-measurements) only for the matching linked IDs. It is an XY-derived association, so some close particle identities can remain uncertain. Unmatched detections have no mapping row. Remake this table after changing the linker. A short clip has less context than a full sequence and the published IDs use the whole scene. Prefer complete scenes for quantitative comparisons.

For the released evaluation recording, follow the [separate 260745 audit](validation-protocol.md#reproduce-the-particle-comparison-on-the-released-images) after fixing the model and saving its predictions. The `--published-validation` flag reads the validation split. The resulting mapping is for evaluation only.

The [four-way comparison](tracking-results.md#how-do-correction-and-splitting-affect-ranked-triplets) shows how these settings change the number of mergers found at a fixed review budget, with commands to repeat it on the same particle detections.

To isolate individual changes, repeat `ra3d link` on the **same** phase run with `--estimates original` and the same repair policy. For each choice of estimates, compare `--depth-repair off` and `split`. Keep the input detection ledger and optical origin fixed across these comparisons. Use separate directories at every step.

To use these mappings in a new collision detector, follow [the five-scene training recipe](phase-training.md).

### Check one labeled recording

Use [audit_linked_tracks.py](../examples/audit_linked_tracks.py) when you have one raw linked table and known particle positions. It uses the same XY assignment as the development audit. Supply one row per particle and frame with `frame`, `particle_id`, `x_px`, `y_px`, `z_um` and `diameter_um`. If `center_in_volume` is present, the script keeps rows marked 1. Otherwise provide only in-volume particles. Check the frame range and units on both files. A `scene_id` or `synth_seed` column, when present, must agree with `--scene-id`.

The following example uses a constant population of 200 in-volume particles in 6,000 frames. Change the paths, scene and calibration for your data. Omit `--particles-per-frame` for a variable population. Supply `--first-frame` when numbering starts at a value other than zero.

```bash
python examples/audit_linked_tracks.py --scene-id 42 --frames 6000 --particles-per-frame 200 \
  --particles labels/particles.csv --tracks runs/link/trajectory3d.parquet \
  --measurement-first-plane-um 74900 --volume-front-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --output runs/tracking-audit
```

The two origins can differ. The script compares `measurement_first_plane_um + (z − 1) × slice_spacing_um` against `volume_front_um + z_um`. It saves the ID assignments in `mapping.parquet`. In `tracking.json`, `all_matched` reports errors only on matched observations. Read it alongside `coverage` and the link counts at separations of 1, 10, 30 and 100 frames.

When comparing instruments, use `--truth-xy-um` for physical labels and `--xy-gate-um` for a common assignment radius. The first flag reads `x_um` and `y_um` from the labels, ignoring any pixel columns from a different camera. The second converts the radius to pixels using the pitch of the table being audited. For example, 80 µm corresponds to 8 pixels at 10 µm/px and 6.25 pixels at 12.8 µm/px. Without either gate option the default remains 8 pixels.

```bash
python examples/audit_linked_tracks.py --scene-id 42 --frames 6000 \
  --particles labels/particles.csv --truth-xy-um --xy-gate-um 80 \
  --link-run runs/linked-physical --volume-front-um 74900 --output runs/physical-audit
```

`--link-run` checks the table hash and reads its pitch, slice spacing and first plane. Supply any missing calibration explicitly. The volume front is the optical distance at which the label depth is zero. If the **labeled particles** use `track_id` as their identity column, add `--truth-id track_id`. Identity numbers may differ from the tracker's assigned IDs. Supply independent labels so the correspondence is meaningful.

For example, in the [low-rate development recording](rare-collisions.md) 260748, 1,176,361 of 1,200,000 particle observations matched. Of 749,775 same-particle pairs 100 frames apart, 696,250 retained one track ID at both endpoints. This gives **92.86%** for `endpoint_pairs.100.recall`. Restricting the denominator to the 720,170 pairs with both endpoints detected gives **96.68%** for `association_recall`. Neither quantity measures collision recall or guarantees that the intervening track was uninterrupted.

### Compare two tracking runs on shared particles

When you compare optical systems, consider both the particles that disappear and those you can measure in both runs. For example, a shorter scan can exclude the most difficult depths and lower the mean error of the remaining detections. Use the [same simulated motion](simulation.md#change-the-optics-while-keeping-the-same-particle-motion) or an equivalent pair of labeled recordings. Run the preceding audit twice with the same physical labels, frame range and `--xy-gate-um`. Set the pitch, first plane and volume front separately for each recording.

Pass each audit directory together with the **exact track file** that you audited. The [comparison script](../examples/compare_tracking_audits.py) checks the particle, observation and mapping files against their recorded checksums. It joins observations by labeled particle and frame. Two trackers may assign completely different numbers to the same path.

```bash
python examples/compare_tracking_audits.py --particles labels/particles.csv \
  --reference runs/physical-audit runs/linked-physical/trajectory3d.parquet \
  --other runs/second-audit runs/second-link/trajectory3d.parquet \
  --lag 100 --output runs/paired-tracking.json
```

| Field | Which observations count |
| --- | --- |
| `coverage` | Every in-volume labeled particle at each frame. Check `both`, `lost` and `gained` before interpreting the errors. |
| `common_errors` | Only particle observations matched in both recordings. XY is the lateral distance in µm. Depth and diameter use measured minus labeled values in µm. |
| `all_pairs` | Every pair of observations of the same labeled particle at the requested separation. Success requires a match at each endpoint and the same assigned ID within the run. |
| `common_pairs` | Only pairs for which **both runs** detected **both endpoints**. This isolates continuity among jointly observed particles. |

Choose 1, 10, 30 or 100 frames. Each count lists the eligible total, successes in each run, successes shared by both, losses and gains relative to the reference. An error summary with `n = 0` means the two runs have no matched observations in common. For a short example, see the [128-frame comparison](simulation.md#compare-the-same-particles-in-both-runs).

## Historical measurement assets and training

RA3D's `models` tier contains the **collision** models. Starting with RA3D 0.1.1, the separate HoloD3 training/evaluation bundles, four production weights and two detector initializers are also publicly available through the [RA3D dataset](https://huggingface.co/datasets/dnakaikit/RA3D). No login or access request is required. The mirror preserves the original bytes and SHA-256 values of the two upstream sources below.

| Upstream repository | Pinned revision | Contents |
| --- | --- | --- |
| `dnakaikit/HoloD3-datasets` | `8cee42b5290592e7cd36181edbe96d0a8bda57aa` | Six detector/depth/diameter/evaluation bundles, 518,048,228 compressed bytes |
| `dnakaikit/HoloD3-models` | `520e56fca2e6b576bba600a3b64dcb6ce59d4747` | Four production models and two detector initializers, approximately 324 MB |

Select the upstream assets by task.

| Tier | Assets | Compressed/checkpoint bytes, excluding small notices |
| --- | --- | ---: |
| `holod3-models` | Detector, primary depth, fallback depth and diameter production weights | 217,812,731 |
| `holod3-initializers` | Detector architecture and packaged baseline for retraining | 106,565,322 |
| `holod3-training` | Five training bundles, including their original validation/test splits | 493,860,706 |
| `holod3-evaluation` | Twelve paired synthetic benchmark frames, calibration and particle truth | 24,187,522 |

Preview or download the production weights from the RA3D checkout.

```bash
ra3d download --tier holod3-models --output data --plan
ra3d download --tier holod3-models --output data
```

Checkpoints are installed below `data/upstream/holod3/models/production/`. Dataset archives retain their original bundle-root layout. The `--extract` option installs them below `data/upstream/holod3/data/downloaded/`, as required by HoloD3's training ledger. License notices and source provenance accompany each tier under `data/upstream/holod3/ra3d-release/`. The `--split` and `--scene` filters refer to RA3D collision scenes. Each HoloD3 training bundle contains its own original splits and is independent of those filters.

The approved project-owned HoloD3 data use CC BY 4.0, and the primary-depth, fallback-depth and diameter checkpoints use MIT. The YOLO detector and both detector initializers retain **Ultralytics AGPL-3.0** terms, with the license text and corresponding source links supplied alongside them. RA3D's MIT license does not replace those terms. Historical HoloD3 notices are retained for provenance. Their previous private-access wording predates this explicitly authorized publication. See [third-party notices](../THIRD_PARTY_NOTICES.md) and [Ultralytics licensing](https://www.ultralytics.com/license).

HoloD3's source manifests list filenames, sizes and checksums. Its training ledger documents experimental/mixed YOLO data, primary/fallback depth crops, diameter crops, validation splits, initializers and checkpoint selection. Those manifests are the authority for upstream model reproduction. RA3D's six 6,000-frame scenes serve a separate purpose as the collision corpus.

### Prepare upstream retraining without an account

For the original training ledger, use a separate copy of the RA3D working directory with the HoloD3 clone at `bdd7cf0d1ce57a86e7e9205b493ecd5fdc04bc50` under `data/upstream/holod3`. Run from the RA3D checkout.

```bash
ra3d download --tier holod3-models --tier holod3-initializers \
  --tier holod3-training --tier holod3-evaluation --extract --output data
cd data/upstream/holod3
uv sync --frozen --extra gpu --extra train
uv run holod3 verify
uv run holod3 reproduce --stage check
uv run holod3 reproduce --stage all --dry-run
```

After inspecting the dry run, use `uv run holod3 reproduce --stage all` to train. To feed a newly trained detector base into production fine-tuning, add `--yolo-baseline-source reproduced`. The default deliberately uses the published baseline initializer. The [upstream training guide](https://github.com/dainakai/HoloD3/blob/bdd7cf0d1ce57a86e7e9205b493ecd5fdc04bc50/docs/training.md) records hyperparameters, checkpoint selection and reproducibility limits. Its older preparation instructions mention authentication. The RA3D download commands above replace those fetch/login steps. Downloads contain the fixed upstream artifacts.

The release verification resolved every detector image/label, 104,172 primary-depth crops, 30,600 fallback-depth crops, 14,080 diameter crops and all 12 paired benchmark frames through HoloD3's own input checker. All six checkpoint hashes matched. A separate one-frame GPU inference check produced 485 measured particles using the released weights. That execution check did not assess accuracy. [Machine-readable evidence](upstream-verification.json) records the checks and their scope.
