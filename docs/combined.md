# Run both collision detectors from one raw recording

[Get the v0.2.0 weights and check the installation](release-0.2.0.md#downloads) · [Compare methods](comparison.md)

`ra3d infer-combined` starts with unsmoothed particle tracks and writes a single review list. It smooths the recording in memory, predicts contacts with two models and combines their evidence. You need the [four fitted directories](#check-the-four-model-directories) and one complete recording. The command reads no holograms or labels.

On a [new synthetic recording](validation-results.md#a-new-draw-with-2000-mergers), the combination found **1,944 of 2,000 mergers** in 2,000 reviews. [Ranked triplets alone](triplet-duplicates.md) found 1,930. Both found 1,798 in the first 1,800 reviews. Triplets alone skip smoothing and can be a better starting point for a short review. Check this trade-off on recordings from your instrument.

## Start with a linked recording

For external positions in µm or a change in pixel pitch, slice spacing, reconstruction interval or field shape, [normalize the unsmoothed tracks](physical-tracks.md) first. Use that directory with `--link-run` and repeat its event origin. The normalized directory supplies the field dimensions and frame rate.

After [linking the HoloD3 measurements](upstream.md#link-and-smooth), use either a full or compact link directory. The example reports depth from a plane 74,900 µm from the camera. Change the event origin, frame rate, image size and recording ID for your experiment. Use a new output directory for each recording.

```bash
ra3d infer-combined --models models --link-run runs/42/link \
  --scene-id 42 --event-origin-um 74900 --fps 4000 --image-size-px 1024 \
  --output runs/42/combined
```

The [link record](upstream.md#use-the-link-directory-for-collision-detection) supplies the checked raw table, pixel pitch and slice spacing. If the first plane is missing, supply `--measurement-first-plane-um`. The reported depth uses the difference between the measurement and event origins. A 10 mm mismatch can leave plausible XY positions while moving every contact outside the depth tolerance.

Use [`export-events`](physical-tracks.md#report-depths-from-another-origin) to report the same predictions from another depth origin. When comparing independent inferences at different origins, [`--stable-depth-features`](physical-tracks.md#reduce-sensitivity-to-round-off-during-inference) reduces sensitivity to numerical noise in nearly linear tracks.

**Have a CSV or Parquet file?** Specify the [raw observation columns and calibration](custom-data.md#trajectory-table-and-units) directly. To try the command with a small recording, use the following example with the fitted models. The first line creates local observations and can be skipped if you already generated the [two-merger demo](triplet-demo.md).

```bash
python examples/make_triplet_demo.py --output runs/pair-demo
ra3d infer-combined --models models --tracks runs/pair-demo/tracks.csv \
  --scene-id 42 --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --output runs/pair-demo/combined
```

With the development weights the two child observations are on tracks 13 and 23 at frames 36 and 94. Both contacts enter as `added`. The trajectory detector found no continuing track for those two examples. Only the first contact matches the [strict 3D tolerances](triplet-demo.md#compare-two-matching-rules).

## Read the output

Run `ra3d review --run runs/42/combined` to [inspect the contacts](review.md). The review copy in `tracks.parquet` contains the original observations. Use the first rows of `predictions.csv` or `predictions.parquet` for a fixed review budget. Use `candidate_frame`, `x_um`, `y_um` and `z_um` for the final contact estimate.

| `triplet_action` | What the row represents |
| --- | --- |
| `original` | A trajectory proposal without assigned triplet support. |
| `supported` | The triplet contributes to the score. The trajectory estimate supplies time and position. |
| `localized` | The triplet also supplies the final time and position. Compare `candidate_frame_before_triplets` and `triplet_frame`. |
| `added` | A separate proposal from the triplet detector. Parent and child observations can use three different IDs. |

Check the original observations at `parent_frame` and `child_frame` when those are available. A particle may be first observed after physical contact. Scores order the list for review. Multiple rows can refer to the same merger. Count distinct verified contacts when estimating collision frequency.

The `run.json` file records the raw-file and prediction checksums, acquisition units, depth origins and triplet model. Under `audit`, inspect `smoothing` for the selected parameters and fit, `trajectory` for the second model and its training ranks, `onset` for revised contact times and `fusion` for how many contacts gained support. The smoothed table exists only in memory, so its file checksum is empty.

| Option | When to use it |
| --- | --- |
| `--compact` | Keep only the final Parquet predictions and run record. Retain the input tracks separately. |
| `--tree-device native --cpu-threads 4` | Use the [optional C++ extension](performance.md#speed-up-inference-on-a-cpu) for smoothing and both detectors. The default CPU path uses NumPy smoothing. |
| `--tree-device cuda:0` | Use an [NVIDIA GPU](performance.md#score-tree-ensembles-on-a-gpu) for the 24- and 77-feature trajectory classifiers and the 115-feature triplet classifier. Smoothing and motion verification still run on the CPU. |
| `--selection fixed` | Use the default smoothing parameters for a short test. Automatic selection needs a track with at least eight observations. The reported full-recording results used automatic selection. |
| `--keep-alternatives` | [Keep both estimates](alternative-positions.md) and reduce the priority of nearby repeats. This mode retains all trajectory and child locations, using only `original` and `added`. |

On development recording 260740 an RTX 4080 SUPER scored 679,700 trajectory candidates at the first stage, 217,933 at the second and 207,588 parent pairs with a child. The final 30,316-row Parquet file matched the native CPU result byte for byte. This comparison checks agreement. Choose a device by timing a complete run on your hardware, including GPU setup.

## Check the four model directories

Point `--models` at a directory containing all four entries below. If you have a local package with these weights, use its `models` directory. A source checkout alone does not include the fits. The public `ra3d download --tier models` supplies the historical image models. To build your own v6 fits, start from the [training project](phase-training.md#prepare-five-development-scenes). Use independent recordings for evaluating the resulting detector.

| Directory | Contents and preparation |
| --- | --- |
| `contact-delayed/` | [Triplets v6](triplet-delays.md#fit-and-run) with `triplets.json`, trained with `--verify-delays`. Keep the saved folds for training the onset classifier. |
| `onset/` | [Onset classifier](triplet-onset.md#fit-with-omitted-recordings) trained for that exact triplet fit. Keep `onset.json` and `onset.safetensors` together. |
| `trajectory/` | [Trajectory v6 with contact timing](contact-timing.md#fit-a-model-and-score-a-recording) with `trajectory.json`. Use the model trained from prepared trajectories. |
| `ranks/` | [Static scores from training folds](trajectory-only.md#use-training-ranks-when-collisions-are-rare) for that trajectory model. Keep `rank.json` with `scores.safetensors`. |

Both v6 models can be full fits or numeric exports. Copy each complete directory. RA3D checks the onset classifier against the triplet model and the ranks against the trajectory model. If a pairing fails after refitting, rebuild its companion from the corresponding training files. For a custom arrangement of directories or to save intermediate tables, use the [staged commands](#keep-the-intermediate-results).

## What the command computes

1. Read one recording and select the [smoothing parameters](performance.md#smooth-linked-trajectories). The trajectory model proposes encounters from the raw tracks, scores motion on the corresponding smoothed tracks, applies training ranks and [projects contact positions](event-projection.md) with XY blending.
2. Independently search the original tracks for two parents and a child. Apply the [velocity correction](velocity-blend.md) and [onset classifier](triplet-onset.md) before combining the lists. The standalone duplicate penalty is off.
3. A triplet with score at least 0.05 can support the highest-ranked trajectory proposal within five frames, 350 µm in XY and 2,500 µm in depth. Only the strongest supporting triplet contributes. At 0.20 or above the triplet can replace the location or add a contact if no proposal covers it. The trajectory weight is 0.2. For an associated pair with trajectory score `p` and triplet score `q`, the [ranking score](triplet-ranking.md) is `1 − (1 − p)^0.2 (1 − q)`.

The association limits are wider than the tolerances for [evaluating detections](validation-results.md#what-counted-as-a-match). Evaluation still pairs each contact with at most one annotated merger.

## Keep the intermediate results

These commands reproduce the default CPU calculation with files between steps. Use the same calibration throughout. The first command writes the smoothed tracks and the second saves the trajectory detector's predictions. For native execution add `--backend native` to smoothing and `--tree-device native` to both inference commands.

```bash
ra3d smooth --tracks runs/42/link/trajectory3d.parquet --cpu-threads 4 \
  --output runs/42/smoothed.parquet
ra3d infer-tracks --tracks runs/42/smoothed.parquet --link-run runs/42/link \
  --model models/trajectory --rank-reference models/ranks --blend-xy \
  --scene-id 42 --event-origin-um 74900 --fps 4000 --image-size-px 1024 \
  --compact --output runs/42/trajectory
ra3d infer-triplets --link-run runs/42/link --base-run runs/42/trajectory \
  --model models/contact-delayed --onset-model models/onset --blend-velocity \
  --scene-id 42 --event-origin-um 74900 --fps 4000 --image-size-px 1024 \
  --base-weight 0.2 --output runs/42/staged
```

## Reuse the models in Python

Load the [combined detector](../src/ra3d/combined.py) once outside a loop. Pass a complete raw recording to each call. The returned table and diagnostics stay in memory. If you need review files, `infer_combined` also accepts a loaded detector as its second argument.

```python
from ra3d.combined import CombinedDetector
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.tracks import read_tracks

detector = CombinedDetector("models")
raw = read_tracks("runs/pair-demo/tracks.csv")
events, audit = detector.predict(
    raw,
    scene_id=42,
    calibration=DepthCalibration(74900, 74900),
    units=Units(pixel_pitch_um=10, slice_spacing_um=100, fps=4000, image_size_px=1024),
)
print(events[["review_rank", "candidate_frame", "score", "triplet_action"]].head())
print(audit["fusion"])
```

## Time the complete command

The [benchmark](../examples/benchmark_combined.py) starts a fresh Python process for each CLI command, including model loading, automatic smoothing, scoring, input reads and output writes. It measures both routes in compact mode. The staged route writes the smoothing and trajectory results as well as the final list. The single command writes only the final list and run record.

| Development recording | Raw observations | Final proposals | Three steps → one command (s) | Time saved | Three steps → one command (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260740 | 1,222,686 | 30,316 | 11.84 → 8.68 | 26.7% | 89.48 → 7.30 |
| 260748 | 1,217,482 | 17,116 | 10.17 → 7.05 | 30.7% | 73.77 → 4.03 |

Both approaches produced **byte-identical final prediction files** in every trial. These are medians of four alternating pairs after one warm-up pair per recording on an Intel Core i7-14700K, four pinned cores, RA3D `e70cf74`, native execution and numeric model exports. Each recording spans 6,000 frames. The [individual trials](combined-timing.json) include model, input and prediction checksums. Output sizes sum the files before cleanup, in decimal MB. They exclude the shared inputs and model files.

The clocks start with existing linked tracks. These measurements preceded the [parallel depth fit](performance.md#smooth-linked-trajectories), which accelerates smoothing in both workflows. For particle detection and linking, see the [upstream timing](validation-inputs.md#how-long-did-the-measurement-take). For accuracy, see the [separate evaluation](validation-results.md), which used the same model weights and staged calculations on other recordings.

```bash
python examples/benchmark_combined.py --models models --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --tree-device native --cpu-threads 4 --repeats 4 \
  --output runs/42/combined-timing.json
```

Adjust the acquisition settings to match the raw file. The benchmark checks every final Parquet checksum along with the input, model and auxiliary weight hashes. Verification and cleanup happen outside the timed steps. Use `--tree-device cpu` to compare the two workflows without compiling the extension.

For the updated depth fit and lighter imports, see [process startup and peak memory](track-runtime.md#measure-startup-and-peak-memory). That study used a full environment with numeric exports. A separate [CPU setup without PyTorch](track-runtime.md) can also run these models and open a review list. See [portable CPU timings](track-runtime.md#timing-a-complete-recording) for measurements from linked tracks through compact output, including the memory cost of parallel feature extraction.
