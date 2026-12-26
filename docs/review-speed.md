# How long does it take to get a review list?

The triplet detector can start with one raw HoloD3-Linker table. The trajectory detector also uses a smoothed table. For either detector, use the default output if another person needs to open the run and inspect the tracks. Use `--compact` if you already keep the tracks and only need the ranked events.

Running one command per recording? With numeric weights and native CPU scoring, [starting a fresh process and writing compact predictions](track-runtime.md#measure-startup-and-peak-memory) took 1.22 s for ranked triplets and 6.40 s for both detectors on 260740. The same guide covers running from source without PyTorch.

Starting from particle detections? [Linking has its own compact option](upstream.md#time-and-storage-for-linking). It saved about 1 GB of exports per recording in two full-length checks. You can still request the regular review files when scoring those linked tracks.

Using **both fitted v6 detectors** from raw observations? [One command including smoothing](combined.md#time-the-complete-command) reduced the median time from 11.84 to 8.68 seconds on 260740 and from 10.17 to 7.05 seconds on 260748. These totals include starting Python and writing compact predictions. The prediction tables were byte-identical to the three-step calculation.

[Latest native timings](#native-timing-with-the-latest-triplet-detector) · [Timing and file sizes](#measure-the-cost-of-saving-a-review) · [Processing the observations](#how-the-search-uses-the-tracks) · [Per-run measurements and file hashes](review-speed.json)

## Timing the trajectory detector with training ranks

The trajectory detector builds a large pool of possible encounters before examining the motion of the most promising pairs. On recording 260740 the first classifier saw **679,700** encounters, the second saw **217,933** and the event model returned **30,266** proposals. The updated screen avoids a full copy of the first table and computes just the three extra ratios needed there. Later, the distance and velocity calculations share observation indices. The regressions for XY, depth and weighted separation reuse the same centered frame numbers, including gaps.

| Recording | Linked observations | Candidate generation (s) | Static features (s) | Full prediction (s) | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260740, 2,000 prescribed mergers | 1,222,686 | 0.734 → 0.586 | 0.399 → 0.352 | 2.678 → 2.391 | 10.7% |
| 260748, 100 prescribed mergers | 1,217,482 | 0.486 → 0.428 | 0.224 → 0.199 | 1.572 → 1.459 | 7.2% |

The times are medians of four alternating pairs comparing `f619439` and `0899daf` on each 6,000-frame development recording. Each prediction ran in a fresh process on four pinned cores of an Intel Core i7-14700K. The timer started after loading both track tables and the numeric trajectory v6 model with [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare). Full prediction includes both listed stages, validation, tree scoring, event selection and coordinate refinement. It excludes files, smoothing and model loading. A separate GPU image job ran on other cores. These measurements describe this machine under that workload.

Every final table matched the saved predictions exactly. An additional untimed comparison also checked the columns of the intermediate candidate, motion and event tables. The [record of all eight pairs](trajectory-screen-speed.json) contains the individual times, model hashes and table checks. To time a prediction after loading the tables, use the [exported model](trajectory-only.md#export-a-trajectory-model) and the matching training ranks.

```python
from time import perf_counter

from ra3d.event_projection import EventProjection
from ra3d.track_model import TrackDetector
from ra3d.tracks import read_tracks

raw = read_tracks("runs/42/link/trajectory3d.parquet")
smooth = read_tracks("runs/42/smoothed.parquet")
detector = TrackDetector("models/timing-numeric", rank_reference="models/phase-ranks")
projection = EventProjection(74900, 74900, blend_xy=True)
start = perf_counter()
events, report = detector.predict(
    smooth,
    candidate_tracks=raw,
    scene_id=42,
    cpu_threads=4,
    tree_device="native",
    projection=projection,
)
print(perf_counter() - start, report["compute_seconds"], len(events))
```

Use the actual [optical origins](depth-alignment.md) for your data. The first value includes input checks. The second times just the detector. The last is the number of proposals.

## Native timing with the latest triplet detector

On recording 260740, a numeric v6 model with [contact onset estimation](triplet-onset.md) processed 1,222,686 linked observations in **0.526 seconds** including file access. That is a 9.7% reduction from the earlier native implementation. With the optional [duplicate ranking](triplet-duplicates.md), the same job took 0.545 seconds. Every output file containing tracks or predictions matched the corresponding earlier file byte for byte.

To use the faster path, [rebuild the CPU extension](performance.md#speed-up-inference-on-a-cpu) after updating the source. Check that the installed version includes the new feature calculation.

```bash
python -c "from ra3d import _native; print(hasattr(_native, 'triplet_features'))"
```

A result of `False` means an earlier extension is still loaded. RA3D can use the NumPy feature calculations with that build. With no extension installed, use `--tree-device cpu`. For repeated recordings, create a [reusable detector](triplet-offsets.md#export-a-small-inference-model) once and call `predict` with a different table and scene ID for each recording.

### From a linked file to a review list

The earlier build was `13f5ab6`. The updated build was `3397a52`. Both used the same weights, native CPU trees, four pinned threads on an Intel Core i7-14700K, velocity blending and onset estimation. Each recording covers 6,000 simulated frames. Each time is the median of ten alternating pairs after one warm-up per build. The detector column measures computation within `predict`. Wall time also includes opening the model, reading the raw trajectories and writing the output files. Python startup, hologram reconstruction and linking are outside both measurements. Other tests used separate cores during this comparison.

| Recording and settings | Review candidates | Wall time (s) | Detector time (s) | Wall time saved |
| --- | ---: | ---: | ---: | ---: |
| 260740, review | 5,494 | 0.582 → 0.526 | 0.427 → 0.370 | 9.7% |
| 260740, review and duplicate ranking | 5,494 | 0.596 → 0.545 | 0.431 → 0.380 | 8.5% |
| 260748, 200 particles per frame | 968 | 0.319 → 0.289 | 0.220 → 0.189 | 9.6% |
| 260751, 300 particles per frame | 1,928 | 0.539 → 0.479 | 0.392 → 0.337 | 11.3% |
| 260740, all five measurement changes | 17,661 | 1.158 → 1.071 | 0.852 → 0.765 | 7.5% |
| 260740, compact | 5,494 | 0.504 → 0.445 | 0.433 → 0.376 | 11.6% |

Each updated run finished sooner in all ten pairs for its row. The three configurations of recording 260740 on unchanged measurements use the same fitted detector with that recording excluded. Compact output skips the copied tracks and prediction CSV. The five [measurement changes](triplet-robustness.md) use seed 622913 after linking. Recordings 260748 and 260751 each contain 100 simulated mergers. They use a detector fitted on the original five development recordings.

### Repeated calls with a loaded model

The following measurements include the entire `TripletDetector.predict` call. We loaded the observations and models in advance. Every call used duplicate ranking. For the two lower-rate inputs we also requested [identity suggestions](identity-review.md). Each arm reproduced the saved development predictions in every timed call.

| Input | Triplets scored | Wall time (s) | Time saved | Faster pairs out of 10 |
| --- | ---: | ---: | ---: | ---: |
| 260740, unchanged | 207,588 | 0.403 → 0.375 | 6.8% | 10 |
| 260748, 200 particles per frame | 68,786 | 0.209 → 0.185 | 11.4% | 10 |
| 260751, 300 particles per frame | 175,602 | 0.370 → 0.340 | 8.2% | 10 |
| 260740, all five measurement changes | 389,831 | 0.848 → 0.777 | 8.4% | 10 |

### Where the time went

- At the first call, RA3D checks the split fields of a complete forest together. The model still checks each child index against the length of its own tree. Packing ten forests containing 1,700 trees took 3.29 ms, down from 28.45 ms over 20 paired trials. A reused detector keeps the packed arrays.
- The four offset regressors and the exact-frame classifier share a feature matrix and a worker pool. Each worker processes a group of rows and accumulates the trees in fitted order.
- The [native feature calculation](../src/ra3d/_native.cpp) visits each proposed triplet once to measure the motion of the parents and child, changes in diameter and consistency with volume conservation. It transposes small blocks for contiguous tree reads. NumPy still computes the volume powers and cube root. Positions and velocities use double precision until the final conversion to the 115 single-precision inputs.

The [timing record](native-triplet-timing.json) includes the intermediate build `a6e3bfe` with just the tree changes. We checked the packed fields for 22,860 trees in 132 forests. Across 39 development inputs, all 115 feature columns matched bit for bit on 9,470,916 candidate triplets. The complete predictions matched across 128 tables containing 1,047,693 rows, including [three HoloD3 input pipelines](triplet-inputs.md) and the lower-rate controls. These totals include repeated analyses of the same recordings.

### Sorting proposals and checking motion

A later change in `687b5de` uses a single integer sort when the three observation row numbers fit in 63 bits. For larger recordings it keeps the original three-key sort. The motion check also evaluates the displacement one coordinate at a time. Both changes apply to the portable and compiled paths.

In a [separate four-thread comparison](triplet-order-timing.json) against `0b2b1da`, median native time for a loaded model on 260740 with duplicate ranking fell from 0.374 to 0.366 s. With all five measurement changes it fell from 0.775 to 0.747 s. The difference was smaller when file access was included. On 260751 the newer build finished first in five of ten file pairs. We checked the ordering and features of 9,470,916 triplets across 39 inputs and reproduced all 1,047,693 prediction rows in 128 tables.

## Measure the cost of saving a review

On development recording 260740, both output modes produced **the same 5,494 events**, with identical prediction files. The recording contains 1,222,686 linked observations over 6,000 frames. The counts are proposed events for review, including false positives. See the [accuracy study](triplet-onset.md#accuracy-and-cost) for matches to prescribed mergers.

| Output from the same detector | Review | Compact |
| --- | ---: | ---: |
| `predictions.parquet` | 804,689 bytes | 804,689 bytes |
| `predictions.csv` | 1,807,194 bytes | Omitted |
| `tracks.parquet` | 35,797,006 bytes | Omitted |
| Median from loading files through writing the run | 0.808 s | 0.716 s |

Both modes also save `run.json`. Keeping the tracks elsewhere saved about 37.6 MB per run in this example. We used an exported v6 fit with [velocity correction](velocity-blend.md) and its [onset classifier](triplet-onset.md). Neither model was trained on this recording. The timer includes loading both models and the input file. It excludes interpreter startup, cleanup and the benchmark's separate file checks. Upstream image measurements and linking had already finished.

To repeat the comparison, use a new report path and set the two distances to the [actual calibration](depth-alignment.md). Build the [native extension](performance.md#speed-up-inference-on-a-cpu) first, or supply `cpu` for both devices. Omit both onset options to time the base triplet detector.

```bash
python examples/benchmark_tracks.py --triplets --scene-id 42 --blend-velocity \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --tracks runs/42/link/trajectory3d.parquet \
  --reference models/contact-delayed --alternative models/contact-delayed \
  --reference-onset-model models/onset --alternative-onset-model models/onset \
  --reference-tree-device native --alternative-tree-device native \
  --alternative-compact --cpu-threads 4 --repeats 8 --output runs/42/output-cost.json
```

The script runs each configuration once before timing it. It alternates which runs first in each pair. The JSON report gives `table_bytes`, `median_compute_seconds` and `median_wall_seconds` for both sides. The first time measures detector computation. The second includes loading and writing. Their difference includes validation, model loading and checksums, so it cannot isolate disk performance. The benchmark checks the prediction Parquet hash on every pass and compares both sides when the model and supplements are the same. A compact run has no CSV hash.

To measure two compact configurations, add `--reference-compact`. For the trajectory detector, add the output options to the [trajectory benchmark](performance.md#time-the-exported-v6-models-on-your-recording). You can still [review a compact result](review.md#start-a-review) by supplying the saved prediction table and the corresponding original track file.

## How the search uses the tracks

RA3D checks the numerical columns for missing or infinite values without building a second floating-point matrix for all observations. It checks track and frame IDs, sorts unordered input and rejects duplicate observations. Compact runs benefit from these checks too.

The faster native triplet search prepares its spatial index and checks four future lags while reading the same trajectory rows. A gap, a track ending or a diameter change over 5 µm marks the corresponding lag. Only observations at least 20 µm in diameter enter the search grid. **Smaller observations still count when checking for changes.** For example, a drop from 24 µm to 18 µm marks the one-frame lag, even though the second observation cannot be a parent or child in the grid. The [existing parent and child criteria](triplets.md#how-the-model-works) stay in effect. An older extension falls back to NumPy for this preparation.

When the input already has the expected row order, names and numeric Parquet layout, RA3D can copy the compressed bytes for review. It requires Zstandard compression, no stored index and matching schema metadata. The copy is independent of the source. The program checks its SHA-256 against the input digest before moving it into place. If a copy fails this check, rerun with an input file that stays fixed during inference. A CSV, an unordered table, renamed columns or a different schema takes the ordinary path through validation and Parquet encoding. For `infer-tracks`, the review copy comes from the feature tracks. The raw candidate tracks remain a separate input.

## Compare detector computation on the same tracks

We timed the additional native search change with the weights and observations in memory. The two versions used the same validation and output code. Each cell is a median over 12 timed calls to `TripletDetector.predict` after one warm-up, alternating which version ran first. These times exclude reading tracks, loading weights and saving predictions.

| Development recording and options | Earlier search | Single pass | Faster pairs out of 12 |
| --- | ---: | ---: | ---: |
| 260740, v6 | 0.385 s | 0.367 s | 10 |
| 260740, v6 with onset | 0.414 s | 0.400 s | 10 |
| 260740, five added errors, onset and rescoring | 0.788 s | 0.782 s | 10 |
| 260748, 100 prescribed mergers, onset | 0.211 s | 0.185 s | 11 |
| 260751, 100 prescribed mergers, onset | 0.399 s | 0.347 s | 12 |

All five rows include velocity correction. The last two also include identity suggestions. In the third row, [perturbing the measurements](triplet-robustness.md#which-measurement-errors-mattered) increased the number of triplets from 207,588 to 389,831. The change in median time was small under that workload.

We checked the original observations and six perturbation conditions on each of the five training recordings with its own fit excluded. We also checked three lower-rate recordings and one with no prescribed mergers. All 115 features for **9,470,916 triplets** agreed bit for bit across these 39 cases. With the onset classifier alone and with both supplements, all columns of 78 prediction tables matched exactly, covering 587,180 output rows across repeated analyses. The [machine-readable record](review-speed.json) includes individual results.

## Include model loading and files in the comparison

The following pairs compare the version before both changes (`9704196`) with the version including faster track handling and native search (`13123bc`). Each row gives the medians of eight alternating pairs after one warm-up per version. The **wall** column reports elapsed seconds from reading the model and tracks to saving the run. **Detector** is elapsed time in the prediction step. **CPU** adds the CPU seconds used by all process threads across the entire call. It can exceed elapsed time when threads run in parallel.

| Recording and configuration | Proposals | Wall (s) | Detector (s) | CPU (s) |
| --- | ---: | ---: | ---: | ---: |
| Triplets, 260740 | 5,494 | 1.618 → 0.597 | 0.470 → 0.440 | 1.366 → 1.170 |
| Triplets, 260751 | 1,928 | 2.049 → 0.548 | 0.447 → 0.402 | 1.263 → 0.992 |
| Triplets, 260748 | 968 | 1.346 → 0.324 | 0.259 → 0.223 | 0.788 → 0.594 |
| Triplets, 260740 with five errors | 17,661 | 2.246 → 1.141 | 0.892 → 0.832 | 2.567 → 2.394 |
| Triplets, 260740 with compact output | 5,494 | 0.552 → 0.497 | 0.453 → 0.429 | 1.128 → 1.073 |
| Trajectory model, 260748 | 17,107 | 2.409 → 1.963 | 1.562 → 1.484 | 3.578 → 3.264 |

All triplet runs here used velocity correction and the onset classifier. The trajectory model used the smoothed and raw tracks together, XY projection and training ranks. All rows used the default review output except the compact comparison. Model fits omitted 260740 for that recording. The lower-rate recordings used a model trained on all five development recordings. Every pair produced identical prediction files. In the review runs the saved trajectories also matched byte for byte.

**Disk activity can dominate wall time.** Both versions wrote the same number of track bytes. During profiling, the earlier version spent substantial time closing the Parquet writer after encoding the track table again. The newer version copied these files directly. On this shared machine, an [earlier run of the original detector](triplet-onset.md#accuracy-and-cost) took 0.827 s including file operations on 260740. The earlier number and the first row here were measured at different times. Compare versions in the same session and check both detector and wall time before estimating batch throughput. The compact row avoids both the track copy and CSV in both versions.

We used Linux, an Intel Core i7-14700K, four native CPU threads and numeric weights. The output-mode comparison at the top used a separate CPU set and session. The [record](review-speed.json) includes the per-pass times, CPU sets, version identifiers, file hashes and an additional comparison with just the validation and review-file changes (`740e09c`). It keeps all timed passes, including slow ones. The scripts apply the same thresholds and weights before and after each implementation change. These measurements cover linked synthetic observations. They exclude reconstruction, tracking, smoothing and human review.
