# RA3D

[Documentation](https://dainakai.github.io/RA3D/) · [Interactive comparison](https://dainakai.github.io/RA3D/comparison/) · [Download v0.2.0](https://github.com/dainakai/RA3D/releases/tag/v0.2.0) · [Version history](docs/releases.md)

[日本語で始める](docs/start-ja.md) · [Install](#install) · [Track-only example](docs/physical-tracks.md#score-a-table-in-one-command) · [Choose a detector](docs/choose-detector.md) · [Accuracy](docs/validation-results.md) · [Reproduce the paper](docs/reproduction.md)

**Find possible droplet mergers in 3D particle tracks.** RA3D estimates the frame and position of each contact, ranks candidates for review and lets you inspect the contributing trajectories. Two droplets that cross in an image can still be far apart in depth.

## New in 0.2.0

[Download the track models](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-models-0.2.0.zip) and [run two mergers on a CPU](docs/release-0.2.0.md#run-the-cpu-example). Use positions and diameters in µm, or supply your camera calibration to convert the input. The [release guide](docs/release-0.2.0.md) includes checksums, the optional image refit and the optical control.

With the same published weights and precomputed features, the [three-version comparison](docs/releases.md) found identical ordered output for 25,830 proposals. Single-thread scoring took 7.66 s in 0.2.0 and 15.86 s in 0.1.1. See [the method comparison](docs/comparison.md) for the separate accuracy study.

## Start with your measurements

| What you have | First step |
| --- | --- |
| Linked positions and diameters in µm | [Run the CPU example with two mergers and one crossing](docs/physical-tracks.md#score-a-table-in-one-command), then replace the CSV. No holograms, wavelength or pixel pitch are needed. |
| Tracks in pixels and slice numbers | [Convert the observations before smoothing](docs/physical-tracks.md#start-from-a-link-directory-or-indexed-table). Use the object-plane pixel pitch, first measured plane and depth step. |
| Synchronized holograms | [Check the scan range from the YAML](docs/optical-settings.md#check-the-scan-before-loading-images), then [measure with HoloD3 and link across frames](docs/upstream.md). |
| A different optical system | [Set the wavelength, pitch and reconstruction interval](docs/optical-settings.md). Compare [changing coordinates](docs/physical-tracks.md#check-the-effect-of-changing-coordinates) with [remeasuring the same motion](docs/optical-benchmark.md). Check [whether the same cutoff still works](docs/optical-transfer.md). |
| No model or recording yet | [Try the 35-frame paper demo](#run-the-collision-model-on-a-cpu) with the public weights or [make and normalize tracks locally](docs/physical-tracks.md#try-a-complete-example) without weights. |

**Which weights do I need?** The [public download](#choose-data-by-purpose) provides the [paper detector](docs/algorithm.md), which uses selected hologram reconstructions. For image-free inference, use the [v6 release exports](docs/release-0.2.0.md#downloads) or [fit the triplet detector](docs/triplet-delays.md#fit-and-run). You can [inspect a fitted directory](docs/triplets.md#identify-a-fitted-model) before running it.

**Which detector should I run?** [Ranked triplets](docs/triplet-duplicates.md#run-it) look for two parents and one child in raw tracks, even when the child appears under a new ID. This is the faster option. [Combined inference](docs/combined.md) also smooths the tracks and checks for a disappearing particle near a continuing one.

On [a new synthetic recording](docs/validation-results.md), ranked triplets located **1,930 of 2,000 mergers** in 2,000 reviews. The combination located **1,944**. Both found 1,798 in 1,800 reviews. Each match required agreement within two frames, 100 µm in XY and 500 µm in depth. Use separate labeled recordings to set a counting threshold for your instrument.

<details>
<summary>More tasks, from checking calibration to training a model</summary>

| If you already have… | Start here |
| --- | --- |
| Synchronized holograms | [Measure with HoloD3 and link across frames](docs/upstream.md) |
| HoloD3 measurements without reference labels | [Check which estimates are more consistent across frames](docs/measurement-consistency.md) before linking. |
| Two calibrated runs of the same motion | [Pair proposed contacts by time and physical position](docs/event-agreement.md) without labels, even if the camera distance or track IDs changed. |
| A different wavelength, sensor or reconstruction interval | [Configure the optics](docs/optical-settings.md) and [compare nine measurements of the same particle motion](docs/optical-benchmark.md) |
| A particle simulation in µm | [Render the same motion with two optical setups and check both contacts](docs/simulation.md#change-the-optics-while-keeping-the-same-particle-motion) |
| Positions in µm, a different pixel pitch or a new depth range | [Score physical tracks in one command](docs/physical-tracks.md#score-a-table-in-one-command) with `--physical-tracks` or normalize sensor indices with `--normalize`. No holograms or wavelength needed. |
| Scored events to report relative to a camera or chamber wall | [Change the depth origin](docs/physical-tracks.md#report-depths-from-another-origin) with `export-events`. Keep the same candidates, times, scores and review order. |
| A directory from `ra3d link` | [Load the checked trajectories and optical settings together](docs/upstream.md#use-the-link-directory-for-collision-detection) with `--link-run` |
| One raw linked table | [Check units, gaps and large steps without labels](docs/custom-data.md#inspect-a-recording-before-inference), then [score two parents and a child](docs/triplet-motion.md#run-on-a-linked-recording) or [estimate the contact between observations](docs/triplet-offsets.md) |
| A child first visible several frames after contact | [Train and use the delayed observation model](docs/triplet-delays.md) |
| A large detection before two droplets have merged | [Check for a later contact](docs/triplet-onset.md) and compare the original and revised estimates |
| Several proposals around one apparent merger | [Lower the priority of likely repeats](docs/triplet-duplicates.md) while keeping the original scores and all contact locations |
| Uncertain diameter measurements | [Recheck promising triplets using a second classifier](docs/triplet-rescorer.md) and compare at equal review effort |
| A list of mergers to inspect | [Prioritize likely parent and child identities](docs/identity-review.md) or [label events in the review app](docs/review.md) |
| A track that may still show a parent at contact | [Look for a later observation of the child](docs/identity-review.md#find-a-later-observation-of-the-child) without changing the detected event |
| A high score but no obvious merger | [Check for a track that reappears under a new ID](docs/contact-evidence.md) and compare the observed diameters |
| Labeled mergers with parent diameters | [Check recall by size at a fixed number of reviews](docs/recall-by-size.md#compare-detectors-at-the-same-review-budget) |
| Raw and smoothed trajectories | [Run the trajectory model](docs/trajectory-only.md), [refine contact time](docs/contact-timing.md) or [combine the detectors](docs/triplets.md#combine-with-a-calibrated-run) |
| Tracks and paired images | [Run the image-based model](#use-your-own-data) |
| A batch of linked recordings | [Time the detector and compare output sizes](docs/review-speed.md) before choosing review or compact files |
| 92-feature tables or proposed events | [Score features](docs/reproduction.md#fit-the-3d-deployment-model), [rerank proposals](docs/performance.md#train-and-use-the-optional-model) or [refine positions](docs/event-projection.md) |
| Several labeled recordings | [Train on your measurements](docs/custom-data.md) or [compare models by recording](docs/phase-training.md) |

[Check the input units](docs/custom-data.md#trajectory-table-and-units) and [the first reconstructed plane](docs/depth-alignment.md) before interpreting depth. Changing the first plane can shift event depth by 10 mm in the synthetic setup while leaving projected scores unchanged.

For rare collisions, [check an empty control](docs/performance.md#what-happened-with-no-prescribed-mergers) and [count misses on a labeled recording](docs/rare-collisions.md). In [three simulations at different particle densities](docs/particle-density.md), each with 100 mergers, triplets v6 found 95, 90 and 90 strict 3D matches in 100 reviews. At a fixed cutoff the shorter queues found 89, 88 and 84. These are development results.

RA3D also includes a [2D method](docs/baseline2d.md), [synthetic scenes](docs/simulation.md) and a [review application](docs/review.md). For the separate article-specific evaluation package, see [HDCD-materials](https://github.com/dainakai/HDCD-materials).

</details>

## Install

**Already have numeric triplet or trajectory weights?** You can [run and review linked tracks without PyTorch](docs/track-runtime.md) using the source directory and a short dependency list. The full installation below also supports training, image reconstruction and the paper demo.

Use **Python 3.12** in a fresh environment. If you already have a source archive, extract it and begin with `cd RA3D`. Scikit-learn is pinned because its trained tree representation depends on its version.

```bash
git clone https://github.com/dainakai/RA3D.git
cd RA3D
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
ra3d --help
```

Inference uses the CPU by default. For CUDA, install a PyTorch build appropriate for your driver before installing RA3D. Use `--device cuda:0` for reconstruction and the image-based pipeline. On CUDA, RA3D [overlaps image reads and segmentation with reconstruction](docs/performance.md#overlap-image-reads-and-segmentation-with-cuda). Use `--no-image-prefetch` if CPU resources are limited.

Triplet training runs on the CPU. Install trajectory linking with `python -m pip install -e ".[tracking]"`. Use a [separate environment](docs/upstream.md#install-the-two-environments) for HoloD3.

For faster CPU inference, [build the optional C++ extension](docs/performance.md#speed-up-inference-on-a-cpu) and add `--tree-device native`. In a [four-core benchmark](docs/track-runtime.md#measure-startup-and-peak-memory) of 1.22 million linked observations, ranked triplets took 1.224 s and combined inference took 6.399 s. Both timings include startup, model loading, checks and compact output. Particle measurement and tracking are separate.

<details>
<summary>More timing results and model export options</summary>

On a 6,000-frame development recording with four CPU threads, [v6 triplet detection took 0.88 s instead of 1.80 s and trajectory detection took 3.93 s instead of 8.10 s](docs/performance.md#time-the-exported-v6-models-on-your-recording). Both comparisons include loading the exported model and input tracks and writing review files. Each detector produced identical predictions on both CPU paths. With the latest native feature and tree changes, the [v6 triplet detector with onset estimation](docs/review-speed.md#native-timing-with-the-latest-triplet-detector) took 0.526 s on 1.22 million linked observations, including review files.

For the trajectory and image models, [automatic smoothing](docs/performance.md#smooth-linked-trajectories) of 1.22 million loaded observations took 9.34 s with the default settings, down from 17.72 s in v0.1.1. In a separate comparison with the extension, `ra3d smooth --backend native --cpu-threads 4` took 2.64 s with parallel depth fitting, down from 3.53 s with only parameter selection in parallel. Standalone triplet detection skips smoothing.

Use [`ra3d export-track-model`](docs/trajectory-only.md#export-a-trajectory-model) to reduce the five-recording v6 fit from 20.58 MB to 1.31 MB. For repeated trajectory predictions, the CPU extension accelerates both [finding surviving particles](docs/performance.md#find-nearby-survivors-on-the-cpu) and [selecting contact times](docs/performance.md#select-candidate-times-on-the-cpu). With the model and tracks already loaded, selecting contact times in compiled code reduced median prediction time from 3.57 s to 3.39 s on 6,000 frames with four CPU threads.

For a smaller triplet model, use [`ra3d export-triplets`](docs/triplet-offsets.md#export-a-small-inference-model). The v4 fit for [contact time and position](docs/triplet-offsets.md#what-changed-on-five-development-recordings) went from 12.0 MB to 0.65 MB with identical predictions. With the exported model and a 6,000-frame table already loaded, [parallel search for child particles](docs/triplet-offsets.md#find-the-child-in-parallel) reduced native prediction time from 0.747 s to 0.635 s on four CPU threads.

For large candidate tables, `--tree-device cuda:0` enables [optional GPU tree scoring](docs/performance.md#score-tree-ensembles-on-a-gpu) in `infer-triplets`, `infer-tracks`, `infer-combined`, `infer` and `predict`. This option requires Triton. All five commands run on the CPU by default.

</details>

## Run the collision model on a CPU

The [walkthrough](docs/getting-started.md) explains the expected 177 wide candidates, 115 scored candidates and 12 proposed events. Keep the working directory at the checkout root.

```bash
ra3d download --tier demo --tier models --output data --extract
ra3d infer --tracks data/demo/tracks.parquet --acquisition data/demo/acquisition.yaml \
  --model data/models/paper --scene-id 260745 --device cpu --cpu-threads 2 --output runs/first
python examples/inspect_run.py runs/first --top 3
ra3d review --run runs/first
```

The score determines review order. A high score alone cannot confirm a collision. Review the trajectories and reconstructed frames before counting any events.

## Review supplied predictions

```bash
ra3d download --tier demo --output data --extract
ra3d review --predictions data/demo/predictions.parquet \
  --tracks data/demo/tracks.parquet \
  --acquisition data/demo/acquisition.yaml \
  --workspace runs/demo-review
```

Open the local address printed by the command. Rotate the 3D trajectories, play frames, build a reconstructed event movie, and label candidates as collision, noncollision, or ambiguous. Notes and revision history are stored in local SQLite. Export labels directly from the page. No cloud account, external JavaScript, or review server is required. See [local review](docs/review.md).

## Choose data by purpose

The [Hugging Face release](https://huggingface.co/datasets/dnakaikit/RA3D) contains the paper weights and selectively downloadable data. The `models` tier supplies the published detector used in the demo. For triplets, use the [release model directory](docs/release-0.2.0.md#downloads) or [fit the verifier](docs/triplet-motion.md#refit-without-sharing-recordings-between-stages). The five phase-overlap measurement weights also require a [separate installation](docs/upstream.md).

```bash
ra3d list-data
ra3d download --tier features --tier labels --split train --output data --plan
ra3d download --tier features --tier labels --split train --output data
ra3d download --tier models --output data
```

| Your task | Tiers to download |
| --- | --- |
| Refit the paper collision model | `features`, `labels` |
| Fit triplets on the published recordings | `tracking`, `labels` (train split) |
| Fit triplets on updated HoloD3 measurements | [Remeasure the training recordings](docs/phase-training.md#prepare-five-development-scenes) using `holograms`, `tracking`, `labels` and the HoloD3 weights |
| Fit the score-only motion model | `predictions`, `tracking`, `labels` (train split) |
| Fit the [image-based context model](docs/image-context.md) | Add `features` and `scores` to the motion training tiers |
| Evaluate the paper's frozen results | `predictions`, `labels` |
| Predict from precomputed paper features | `features`, `models` |
| Recompute candidates or trajectory features | `tracking` |
| Start from detected particles | `detections` |
| Use completed image features in a new experiment | `image-complete` |
| Reconstruct images or regenerate image features | `holograms`, `tracking` |
| Reproduce the depth-free counterpart | `baseline2d`, `labels` |
| Run upstream particle detection, depth and diameter estimation | `holod3-models` |
| Retrain and check upstream measurement models | `holod3-training`, `holod3-evaluation`, `holod3-models`, `holod3-initializers` |

Tiers, scenes, splits, and exact byte sizes are recorded in a checksum manifest. Holograms are never downloaded implicitly. The following command downloads paired images for one scene.

```bash
ra3d download --tier holograms --scene 260745 --extract --output data
```

See [data layout and download controls](docs/data.md), including the distinction between `paper92` and `image_complete92`.

The four original HoloD3 tiers add about 842 MB before extraction and include separate license notices for YOLO assets. The five phase-overlap files require a separate installation. The [upstream guide](docs/upstream.md) gives the clone, download, verification and retraining commands.

## Reproduce the paper

```bash
ra3d download --tier predictions --tier labels --output data
ra3d reproduce --data data --output runs/paper-evaluation
```

The evaluator uses maximum one-to-one event matching under the paper's projected-XY protocol: ±5 frames and 350 µm in XY, without a Z gate.

| Method | Development nested OOF AP | Terminal validation AP |
| --- | ---: | ---: |
| RA3D 3D | 0.9110463792 | 0.9171254959 |
| Depth-free 2D | 0.8889090248 | 0.8993428951 |

To train the complete 3D deployment model from the staged data:

```bash
ra3d download --tier features --tier labels --split train --output data
ra3d train --paper-root data --output models/refitted --device cuda:0
```

Completed classifiers and training stages are checkpointed. Reissue the same command after interruption. To recompute nested evaluation as well, download both splits and run `ra3d reproduce --data data --output runs/refit --refit --device cuda:0`. This refits from the published scene-wise candidate tables. [Reproduction documentation](docs/reproduction.md) explains upstream regeneration, split boundaries, explicit score reuse, and numerical tolerances.

## Use your own data

If your file already contains `track_id`, `frame`, `x_um`, `y_um`, `z_um` and `diameter_um`, [run either v6 detector directly on the physical table](docs/physical-tracks.md). The result includes the contact frame, position in µm and a review rank. Use [a common depth origin](docs/physical-tracks.md#report-depths-from-another-origin) when comparing recordings.

For raw linked trajectories, the [triplet detector](docs/triplets.md) reads one table without smoothing. Supply your actual acquisition geometry. For repeated processing in Python, you can [load the triplet weights once](docs/triplets.md#run-the-detector) or [reuse a trajectory model](docs/trajectory-only.md#process-several-recordings-without-reloading-weights).

The published image-based detector takes this path through the data.

```text
Synchronized holograms + optical calibration
    → HoloD3 detections / depth / diameter
    → HoloD3-Linker trajectories
    → Raw tracks for candidate geometry + smoothed tracks for motion
    → Collision candidates → 77 trajectory features
    → Selected image reconstructions → 92 features
    → Relation attention → Event selection → Coordinate correction
    → Optional motion reranking → Local visual review
```

For the paper-style trajectory setup, use the same frame and track IDs in the original linked table and the smoothed table. Omit `--candidate-tracks` to use one table for both steps.

```bash
ra3d infer --tracks my-scene/tracks.parquet --candidate-tracks my-scene/trajectory3d.parquet \
  --acquisition my-scene/acquisition.yaml \
  --model data/models/paper --scene-id 1 \
  --output runs/my-scene --device cuda:0
ra3d review --run runs/my-scene --device cuda:0
```

For existing feature tables, use `ra3d predict --features ... --model ... --output ...`. For training, prepare independent labeled scenes in a project YAML, run `ra3d prepare-training`, then `ra3d train --prepared ...`. The [custom-data guide](docs/custom-data.md) defines every required input, coordinate convention, truth annotation, split, and command. Sparse visual reviews are not automatically treated as exhaustive event truth.

## Tested improvements

The following table summarizes five **synthetic development recordings** with 10,000 prescribed contacts. Each fit excluded the recording it scored. We used these recordings for model selection. Projected matching allows five frames and 350 µm in XY. Strict 3D matching allows two frames, 100 µm in XY and 500 µm in Z.

| Comparison | Result |
| --- | --- |
| [Keep the v6 detector fixed and replace its measurements](docs/triplet-inputs.md#compare-the-same-v6-model-on-three-inputs) | With 10,000 reviews, strict matches rose from 7,839 on published tracks to 9,176 with the updated HoloD3 pipeline at the same first plane and 9,585 on the calibrated interval. |
| [Rank a combined review list](docs/triplet-ranking.md) | At 10,000 reviews, v4 alone found 9,558 strict matches. Adding trajectory detections gave 9,639 with the default ranking and 9,652 with a base weight of 0.5. |
| [Keep both estimates of a contact](docs/alternative-positions.md) | At the same base weight of 0.2, preserving alternative locations raised strict AP from 0.9722 to 0.9792. It gave two more strict matches in 10,000 reviews and 86 more in the full list. |
| [Use velocity to locate a contact](docs/velocity-blend.md) | Blending measured travel with the learned XY displacement gave 12 more strict matches for triplets and eight more when keeping both contact estimates in 10,000 reviews. |
| [Train with measurement variation](docs/triplet-robustness.md#which-measurement-errors-mattered) | With five simulated measurement and tracking errors applied together, strict AP rose from 0.8247 to 0.8999. On the original tracks, 8,765 of 9,000 projected matches were on the exact annotated frame. |
| [Verify motion with the original two-stage model](docs/triplet-motion.md#development-results) | Projected AP rose from 0.9670 to 0.9822 and strict 3D AP from 0.9321 to 0.9513. At 9,000 projected matches, unmatched reviews fell from 394 to 23. Exact-frame matches fell by 69. |
| [Combine the augmented verifier and the trajectory model](docs/triplet-robustness.md#accuracy-on-the-original-measurements) | Projected AP reached 0.9923 and strict 3D AP reached 0.9639. At 90% projected recall, the combined detector required 9,019 reviews and the augmented verifier alone required 9,014. |
| [Refine contact time using updated HoloD3 tracks](docs/phase-training.md#results-after-refitting-all-collision-stages) | Projected AP rose from 0.9425 to 0.9620. Training cutoffs gave 9,025 versus 9,023 matches and 916 versus 200 unmatched reviews. |
| [Extrapolate parent and child motion](docs/event-projection.md) | Strict 3D AP rose from 0.8042 to 0.8241. Among 8,303 contacts with all three identities verified, depth errors over 500 µm fell from 217 to 29. |

**Published tracks, held-out recording.** [Reranking 26,604 existing proposals](docs/performance.md) increased projected AP from 0.9171 to 0.9321. At 90% recall, unmatched proposals fell from 550 to 338. The [trajectory-only model](docs/trajectory-only.md) reached 0.9237 on that recording. Its 22.84 s run covered all 6,000 frames, including file I/O. This recording and its measurements differ from the development comparison above.

**CPU timing.** On a 6,000-frame development recording, the [original and augmented verifiers](docs/triplet-robustness.md#processing-cost) took 1.96 and 1.99 seconds, respectively, from raw tracks to review files on four CPU threads. In a separate [benchmark of 253,120 precomputed candidates](docs/performance.md), scoring time fell from 12.23 to 4.85 s with identical ordered predictions. Both exclude particle measurement and tracking.

## Documentation

- [日本語で始める](docs/start-ja.md)
- [Inputs in physical units](docs/physical-tracks.md) and [CPU inference without PyTorch](docs/track-runtime.md)
- [Model selection](docs/choose-detector.md), [combined inference](docs/combined.md) and [independent evaluation](docs/validation-results.md)
- [Optical setup](docs/optical-settings.md), [measured performance](docs/optical-benchmark.md) and [contact agreement without labels](docs/event-agreement.md)
- [First run and inspection](docs/getting-started.md)
- [Performance, training the motion model and timing methodology](docs/performance.md)
- [Two parents and a child, with optional motion verification](docs/triplet-motion.md)
- [Contact time and position from raw linked observations](docs/triplet-offsets.md)
- [Contact timing on the same physical events](docs/contact-timing.md#measure-time-error-on-identical-events)
- [Image-based proposal correction and reranking](docs/image-context.md)
- [Algorithm and frozen parameters](docs/algorithm.md)
- [Feature catalog](docs/features.md)
- [Selective datasets](docs/data.md)
- [Training and inference on custom data](docs/custom-data.md)
- [Paper reproduction and validation evidence](docs/reproduction.md)
- [HoloD3 and tracking integration](docs/upstream.md)
- [Local visual review](docs/review.md)
- [Synthetic scenes and hologram generation](docs/simulation.md)
- [Depth-free 2D counterpart](docs/baseline2d.md)
- [Physical consistency and gravitational collision rates](docs/physics.md)

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check src tests examples
ruff format --check src tests examples
```

Tests cover real trajectory-feature reference values, event matching, image-checkpoint recovery, smoothing, safe model round trips, selective data extraction, and review persistence. Larger numerical comparisons are documented separately from the small CI suite.

## Attribution and licenses

RA3D-specific software and collision model artifacts are released under the **MIT License**. Original released synthetic research data use **CC BY 4.0**. Upstream code, datasets, and model checkpoints retain their applicable licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The HoloD3 asset access status is documented explicitly in the [upstream guide](docs/upstream.md).

Please cite the paper, repository version, and dataset revision used in your work. [CITATION.cff](CITATION.cff) contains repository citation metadata. Numerical source provenance is recorded in the package, including source-file hashes and original symbols.
