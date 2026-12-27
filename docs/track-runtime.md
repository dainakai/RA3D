# Run exported models on a CPU without PyTorch

[Get the v0.2.0 weights and check the installation](release-0.2.0.md#downloads) · [Compare methods](comparison.md)

Use this setup when you have **linked tracks and numeric model exports**. It covers triplet and trajectory inference, automatic smoothing, [combined inference](combined.md), evaluation, and interactive trajectory review. It also works with the small [two-merger example](triplet-demo.md). You can run these steps on a different machine from the one that measured the holograms.

Look for `deployment.json` and `trees.safetensors` beside `triplets.json` or `trajectory.json`. Keep the whole exported directory. If you have fitted `.skops` files, use the [full installation](../README.md#install) to [export the triplet model](triplet-offsets.md#export-a-small-inference-model) and [export the trajectory model](trajectory-only.md#export-a-trajectory-model) first. Training, the image pipeline, rendering hologram movies and GPU scoring need the full installation. The paper's public model download supplies image models. It does not supply these v6 exports.

## Set up the source directory

Start in the RA3D source directory with Python 3.12. In Bash, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tracks.txt
export PYTHONPATH="$PWD/src"
python -m ra3d --version
```

For PowerShell, use the same [dependency list](../requirements-tracks.txt) and the virtual environment's interpreter.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-tracks.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m ra3d --version
```

This setup runs the source directly. Set `PYTHONPATH` again in a new shell. Where other pages show `ra3d`, use `python -m ra3d` in the activated environment or `.\.venv\Scripts\python.exe -m ra3d` in PowerShell. Leave out `--tree-device native` and `--backend native` unless you have built the optional extension for this interpreter. The command list in `--help` includes the full workflow.

For a [depth coverage check](optical-settings.md#check-the-scan-before-loading-images) before reconstruction, add `python -m pip install "PyYAML>=6"` to this environment. Inference from physical positions alone does not read an acquisition YAML file.

## Check the installation

Place the exported delayed-child model at `models/contact-delayed`. The first command should report `"storage": "numeric"` and list the supported options. The following example generates 470 observations, then scores and evaluates them.

```bash
python -m ra3d inspect-triplets --model models/contact-delayed
python examples/make_triplet_demo.py --output runs/track-example
python -m ra3d infer-triplets --model models/contact-delayed --blend-velocity \
  --tracks runs/track-example/tracks.csv --scene-id 42 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --output runs/track-example/predicted
python -m ra3d evaluate --predictions runs/track-example/predicted/predictions.parquet \
  --truth runs/track-example/truth.csv --protocol 3d --frame-tolerance 2 \
  --xy-tolerance-um 100 --z-tolerance-um 500 --review-budget 1 2 \
  --output runs/track-example/strict
```

With the five-recording v6 triplet export, this produces two proposals. One is within all three tolerances. The other misses the annotated Y position by 120 µm, beyond the 100 µm XY limit. See the [comparison with a wider XY tolerance](triplet-demo.md#compare-two-matching-rules). To inspect the trajectories, run `python -m ra3d review --run runs/track-example/predicted`. You can inspect the parents, child and measurements and save labels without loading the image pipeline.

## Process a linked recording

Use the [four matching model directories](combined.md#check-the-four-model-directories) and a [checked link directory](upstream.md#use-the-link-directory-for-collision-detection). Here the link record contains the optical settings. Set the event origin, frame rate, image size and scene ID to the values for your recording. If the link record lacks the first plane, add `--measurement-first-plane-um` with its measured distance.

```bash
python -m ra3d infer-combined --models models --link-run linked \
  --scene-id 260740 --event-origin-um 74900 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/combined
```

Inspect `runs/combined/predictions.csv` in descending score order. Keep `run.json` with it for the model and calibration settings. To process a single CSV or Parquet file without a link record, use [the manual input example](combined.md#start-with-a-linked-recording).

The thread count also controls [automatic smoothing](performance.md#smooth-linked-trajectories). With four CPU cores, grouping whole tracks for the weighted depth fits reduced NumPy smoothing alone from 5.15 to 3.49 seconds on recording 260740. Triplet inference on raw tracks skips this step.

We installed the eight packages in the dependency list and their prerequisites in an isolated Python 3.12 environment. On recording 260740, the triplet, trajectory and combined commands each produced the same Parquet predictions, CSV review list and track snapshot as the full native installation. This check used no PyTorch, skops, Triton, Pillow or HoloD3 installation. The inputs were already linked.

## Score large candidate tables on a CPU

Use `--tree-device cpu --cpu-threads 4` to run the portable implementation on a four-core machine. This requires no compiler. If several recordings share a CPU, lower the thread count for each job. One thread also limits how many motion windows occupy memory at once.

Two changes reduce the cost of scoring a long recording.

1. **Index the actual tree thresholds.** For each feature, RA3D sorts the distinct split values in the numeric export. It assigns each observation the index of the first threshold greater than or equal to its value, or the next index if it exceeds them all. With thresholds 2 and 5, a value of 2 maps to 0 and a value just above 2 maps to 1. The test `value <= 2` becomes `index <= 0`. Missing values get code 255 and take the stored missing branch. The same indices serve all trees in that classifier. Each tree still contributes its original leaf value in the original order.
2. **Fit independent motion windows in parallel.** RA3D distributes the static trajectory features, motion fits and contact timing features across up to four workers. The triplet verifier first compares competing parents across the whole recording, then splits the selected observations into blocks for fitting. Both detectors restore row order before scoring the next stage.

Indexing runs automatically with scikit-learn 1.7.1 for exported CPU classifiers with at least 128 trees and 32,768 candidate rows, at most 128 input features and no more than 254 distinct thresholds per feature. Each block uses up to 8 MiB for the codes. Regressors and ineligible classifiers keep their original traversal. Neither change requires retraining or re-exporting a model.

### Timing a complete recording

The table compares `f1112f3` with `83b46bf` on two synthetic development recordings. Both versions used the portable environment, NumPy smoothing and the same four [combined model directories](combined.md#check-the-four-model-directories). Each recording spans 6,000 frames. Output rows count proposals before any review cutoff.

| Recording | Linked observations | Output rows | Trajectory stage (s) | Whole process (s) | Time saved overall | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 260740 | 1,222,686 | 30,316 | 6.436 → 4.323 | 13.160 → 10.825 | 17.7% | 1,243 → 1,342 |
| 260748 | 1,217,482 | 17,116 | 3.438 → 2.432 | 9.018 → 7.989 | 11.4% | 907 → 986 |

The whole process includes starting Python, loading the models, checking and reading the linked tracks, smoothing, running both detectors, combining proposals, saving compact output and exiting. The trajectory column covers that detector's computation alone. HoloD3 measurements and linking precede both clocks. Concurrent fits can use more memory.

Each entry is a median of four measurements on four pinned Intel Core i7-14700K cores under Linux. After a warm-up pair we alternated which revision ran first. A separate comparison of `f1112f3` with `d7946fb` isolated threshold indexing. That change alone reduced whole-process time from 13.117 to 12.141 s on 260740 and from 8.952 to 8.546 s on 260748.

All 40 prediction files, including warm-ups in both comparisons, matched the corresponding native Parquet file byte for byte. Across nine development and control recordings, 7,784,124 classifier scores before probability conversion matched the original float64 calculations bit for bit. We also compared every column and row of 225,181 combined proposals with native inference. See [individual timings, model hashes and checks by recording](portable-scoring.json).

To repeat one measurement with GNU time, start from the [checked link directory](upstream.md#use-the-link-directory-for-collision-detection) and adjust the acquisition settings. Choose a new output directory for each run. The compact option saves `predictions.parquet` and `run.json`. Omit it to also save the review CSV and track snapshot.

```bash
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' python -m ra3d infer-combined \
  --models models --link-run linked --scene-id 260740 --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --fps 4000 --image-size-px 1024 --tree-device cpu \
  --cpu-threads 4 --compact --output runs/timed-combined-cpu
```

### Memory while preparing candidates

How much memory should you allow for the whole command? On recording 260740, the portable process used **1,223 MiB** at its peak and the native process used **1,162 MiB**. Both ran on four cores. Leave room for differences in the number of nearby particles, the length of the recording and the other programs on your machine.

The trajectory detector now writes normalized distances, diameter checks and motion flags into the table it just assembled. It releases the shortlist after measuring the trajectories and the larger feature table after choosing contact proposals. The caller can keep using the input tables unchanged.

| Tree device | Recording | Peak RSS (MiB) | Reduction | Whole process (s) |
| --- | ---: | ---: | ---: | ---: |
| `cpu` | 260740 | 1,345 → 1,223 | 9.0% | 10.835 → 10.854 |
| `cpu` | 260748 | 989 → 957 | 3.2% | 7.971 → 7.989 |
| `native` | 260740 | 1,340 → 1,162 | 13.3% | 6.009 → 6.027 |
| `native` | 260748 | 985 → 954 | 3.1% | 4.620 → 4.614 |

This [separate comparison](candidate-memory.json) holds parallelism and threshold indexing fixed. We compared `b444f2b` with `85d05a2` using the same recordings, four cores and compact command as above. For the native rows we used the full installation, [built the extension](performance.md#speed-up-inference-on-a-cpu) and changed `--tree-device cpu` to `--tree-device native`. This also selects native smoothing.

We ran each pair once to warm up, alternated the order for four more pairs and report medians. Peak memory fell in all 16 measured pairs. Median elapsed time changed by less than 0.4% in either direction. All 40 prediction files, including warm-ups, matched the saved native files byte for byte. For a smaller memory budget, [ranked triplets](triplet-duplicates.md#run-it) skip smoothing and the trajectory detector entirely. They produce a different review list.

## Measure startup and peak memory

The CPU track commands now load the image, training and fitted-object libraries only when they need them. This helps when you launch a new Python process for each recording. If you already [reuse a detector in Python](combined.md#reuse-the-models-in-python), you pay the import cost only once.

| Command on recording 260740 | Output rows | Elapsed time (s) | Time saved | Peak resident memory (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Ranked triplets with onset correction | 5,309 | 2.583 → 1.224 | 52.6% | 1,196 → 671 |
| Combined, including automatic smoothing | 30,316 | 7.811 → 6.399 | 18.1% | 1,821 → 1,338 |

These are **complete compact commands** on a Linux Intel Core i7-14700K, four pinned CPU cores, 1,222,686 linked observations and 6,000 frames. Both revisions used the same full environment with the native extension and numeric exports. This isolates the effect of changing imports between `01c1400` and `c64ff95`. The portable setup above was checked for output agreement separately. Timings include Python startup and exit, model loading, input checks, prediction and file writes. They exclude HoloD3 measurement and linking.

Each column reports the median of four runs per revision after a warm-up pair, alternating the order of revisions. All 20 processes, including the warm-ups, produced byte-identical prediction files for the corresponding command. The [trial record](numeric-startup.json) gives command lines, versions, hashes, times and memory in KiB. The [earlier study of three separate commands](combined.md#time-the-complete-command) used a different baseline.

To measure one run on Linux, use GNU time with a new output directory. The example assumes the [native extension](performance.md#speed-up-inference-on-a-cpu) is installed.

```bash
/usr/bin/time -f 'elapsed %e s, peak RSS %M KiB' python -m ra3d infer-triplets \
  --link-run linked --scene-id 260740 --event-origin-um 74900 --fps 4000 \
  --image-size-px 1024 --model models/contact-delayed --onset-model models/onset \
  --blend-velocity --downrank-duplicates --tree-device native --cpu-threads 4 \
  --compact --output runs/timed-triplets
```

For a combined run, add `--compact --tree-device native` to the combined example and use the same timing prefix. Compare the `predictions_sha256` field in each run record for the same command and input.

Parquet serialization can change across library versions. For example, on 260740 the portable command with pandas 2.2.3 produced a different file hash from the native reference with pandas 3.0.5. All 30,316 rows and 66 columns agreed exactly after loading both files with the same reader. To check two runs in the same coordinate system, read them in one environment and compare their values, types and order.

```python
import pandas as pd

cpu = pd.read_parquet("runs/timed-combined-cpu/predictions.parquet")
native = pd.read_parquet("runs/timed-combined-native/predictions.parquet")
pd.testing.assert_frame_equal(cpu, native, check_exact=True)
```

This checks the predictions. Keep the recorded checksums for validating the original files and model weights.
