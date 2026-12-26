# How long does it take to get a review list?

The triplet detector can start with one raw HoloD3-Linker table. The trajectory detector also uses a smoothed table. For either detector, use the default output if another person needs to open the run and inspect the tracks. Use `--compact` if you already keep the tracks and only need the ranked events.

[Timing and file sizes](#measure-the-cost-of-saving-a-review) · [Processing the observations](#how-the-search-uses-the-tracks) · [Per-run measurements and file hashes](review-speed.json)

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
