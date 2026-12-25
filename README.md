# RA3D

[First inference](docs/getting-started.md) · [Your own measurements](docs/custom-data.md) · [How the model works](docs/algorithm.md) · [Accuracy and speed](docs/performance.md) · [Reproduce the paper](docs/reproduction.md)

**Find and review possible droplet coalescences in three-dimensional particle tracks.** RA3D searches for a trajectory that ends near a continuing trajectory. It compares possible partners and times using relative motion, diameter changes and reconstructed images, then ranks distinct proposals for review. Each proposal preserves the source pair, raw time, corrected coordinates and a review score.

The optional [triplet detector](docs/triplets.md) can also recognize a merger when both incoming track IDs disappear. Use it alone for fast screening, [verify motion around the proposed contact](docs/triplet-motion.md), or combine it with calibrated RA3D predictions.

Start with the data you have.

| Available input | First step |
| --- | --- |
| No acquisition yet | [Run the 35-frame example on a CPU](docs/getting-started.md) and inspect a proposal |
| Synchronized holograms | [Measure particles with HoloD3 and link them across frames](docs/upstream.md) |
| Raw linked tracks with gaps or changes of ID | [Verify both parents and the child from raw trajectories](docs/triplet-motion.md#run-on-a-linked-recording) |
| Trajectories and no image access | [Run the self-contained CPU model](docs/trajectory-only.md) |
| Raw and smoothed tracks, with a need for precise contact times | [Use observations around the parent-to-child transition](docs/contact-timing.md) |
| Refined events and a calibrated depth origin | [Estimate event position from the incoming and outgoing paths](docs/event-projection.md) |
| Multiple recordings in Python | [Reuse fitted weights and keep compact results](docs/trajectory-only.md#process-several-recordings-without-reloading-weights) |
| Raw or smoothed trajectories | [Check units and prepare the two trajectory inputs](docs/custom-data.md#choose-which-tracks-define-a-candidate) |
| A 92-feature table | Run [`ra3d predict`](docs/reproduction.md#fit-the-3d-deployment-model) |
| Image-based proposals and smoothed tracks | [Change the review order](docs/performance.md#train-and-use-the-optional-model) |
| Image-based proposals plus raw and smoothed tracks | [Refine contact time and position, then rerank](docs/image-context.md) |
| New HoloD3 measurements of the five synthetic scenes | [Refit and benchmark the collision detector](docs/phase-training.md) |
| Independent, fully annotated scenes | [Train on your own data](docs/custom-data.md) |

RA3D also includes a depth-free 2D method, synthetic scene generation and a local review application. For the separate article-specific evaluation package, see [HDCD-materials](https://github.com/dainakai/HDCD-materials). Keep the release, dataset revision and measurement settings together when comparing results.

**Using a pretrained model with new HoloD3 measurements?** [Check the first reconstructed plane](docs/depth-alignment.md). A change of origin can shift event depth by 10 mm in the synthetic example while leaving projected scores unchanged.

### Tested improvements

- **Two parents and a child.** On five synthetic development recordings, [motion verification](docs/triplet-motion.md#development-results) improved projected AP from 0.9670 to 0.9822 and strict 3D AP from 0.9321 to 0.9513 over single-stage triplets. For 9,000 projected matches the review list included 23 unmatched proposals, down from 394. Exact-frame matches fell by 69. Combining verified triplets with the trajectory model reached 0.9906 projected AP and 0.9595 strict 3D AP. The standalone verified detector took [1.75 s from linked tracks to review files](docs/triplet-motion.md#parallel-search) on one 6,000-frame recording with four CPU threads.
- **Motion reranking.** On the held-out synthetic sequence, ranking the same 26,604 proposals by motion consistency raised event AP from 0.9171 to 0.9321. At 90% recall the review list contained 338 unmatched proposals, down from 550. This comparison uses the original particle tracks. Reranking is opt-in.
- **Updated HoloD3 tracks.** On five synthetic development recordings, [refitting all collision stages with each recording omitted](docs/phase-training.md#results-after-refitting-all-collision-stages) raised projected AP from 0.9425 for the standard trajectory model to 0.9620 with contact timing. At cutoffs chosen on the other recordings, unmatched reviews fell from 916 to 200 with 9,025 and 9,023 matches respectively out of 10,000 events. These results use different tracks and scenes from the held-out comparison above.
- **Position accuracy.** On the same five development recordings, [projecting the parent and child trajectories](docs/event-projection.md) raised strict 3D AP from 0.8042 to 0.8241. For 8,303 events with verified parent and child identities, depth errors greater than 500 µm fell from 217 to 29.
- **Contact timing.** On 8,309 development mergers with both parents and the child identified in the tracks, [using the observed transition](docs/contact-timing.md#measure-time-error-on-identical-events) reduced mean absolute timing error from 0.634 to 0.514 frames. This comparison uses the same original proposals and excludes 1,691 events without enough evidence.
- **Inference from trajectories alone.** The [CPU trajectory model](docs/trajectory-only.md) reached event AP 0.9237 on that sequence. It processed the raw and smoothed tracks for all 6,000 frames in 22.84 s including file I/O, without reading a hologram.
- **CPU scoring.** On 253,120 precomputed development candidates, four-thread scoring took 4.85 s instead of 12.23 s, preserving every ordered output in the controlled comparison. This excludes reconstruction, tracking and feature extraction. See [methods and benchmark commands](docs/performance.md).
- **Updated measurements.** [HoloD3](https://github.com/dainakai/HoloD3) can supply phase-overlap corrected depths and diameters to [HoloD3-Linker](https://github.com/dainakai/HoloD3-Linker). The adapter preserves fractional slices and records measurement sources. Use the [upstream guide](docs/upstream.md) to select the new or historical path.

All computation is Python. CPU execution is supported. CUDA accelerates holographic reconstruction and attention training. The repository contains code and small numerical fixtures. Large data and model assets are downloaded selectively from the [RA3D dataset on Hugging Face](https://huggingface.co/datasets/dnakaikit/RA3D).

## Install

Use **Python 3.12** in a fresh environment. Scikit-learn is pinned because its trained tree representation depends on its version.

```bash
git clone https://github.com/dainakai/RA3D.git
cd RA3D
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
ra3d --help
```

For CUDA, install a PyTorch build appropriate for your driver before installing RA3D. Use `--device cuda:0` on reconstruction, inference, training, and review commands. `--device cpu` is the default. Install trajectory linking with `python -m pip install -e ".[tracking]"`. Use a [separate environment](docs/upstream.md#install-the-two-environments) for HoloD3.

For large candidate tables, `--tree-device cuda:0` enables [optional GPU tree scoring](docs/performance.md#score-tree-ensembles-on-a-gpu) in `infer-tracks`, `infer` and `predict`. This option requires Triton. The default installation can run all three commands on the CPU.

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

```bash
ra3d list-data
ra3d download --tier features --tier labels --split train --output data --plan
ra3d download --tier features --tier labels --split train --output data
ra3d download --tier models --output data
```

| Your task | Tiers to download |
| --- | --- |
| Refit the collision model | `features`, `labels` |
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

Tiers, scenes, splits, and exact byte sizes are recorded in a checksum manifest. Holograms are never downloaded implicitly. To obtain one scene's paired images:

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

Start at the stage you already have:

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

## Documentation

- [First run and inspection](docs/getting-started.md)
- [Performance, training the motion model and timing methodology](docs/performance.md)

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
