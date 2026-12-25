# Train RA3D on the updated HoloD3 tracks

This recipe rebuilds the CPU collision detector on five synthetic scenes measured with the phase-overlap model. Use it to compare an existing detector with a new fit after changing the particle measurements or track splitting. If you already have weights and want to score your own tracks, start with [trajectory inference](trajectory-only.md#start-with-a-fitted-model). See [the independent test](performance.md) for the comparison on published tracks.

## Prepare five development scenes

1. Follow [the installation instructions](upstream.md#install-the-two-environments) for HoloD3 and HoloD3-Linker. The phase-overlap route requires the separate phase checkpoints. The four historical measurement weights alone are insufficient.
2. Repeat the [full-scene audit](upstream.md#compare-particle-and-track-accuracy) for 260740, 260741, 260742, 260743 and 260744. Each has 6,000 synchronized pairs and 2,000 simulated collisions. Use the simulated front of 74,900 µm for the first reconstruction plane, 100 µm spacing, 1,024 planes, 10 µm pitch, YOLO, phase-overlap-i56, rim correction and split repair. Keep the XY assignment radius at eight pixels. Use separate `runs/<scene>/phase`, `link` and `audit` directories. Check the [pooled settings and errors](tracking-results.md) before training.
3. Smooth each linked table with automatic parameter selection. Copy [the project template](../examples/phase-training.yaml) into the same `runs` directory. The template assumes the downloaded labels are in `data/labels/train` beside `runs`. Start in a fresh output tree and keep every scene's raw and smoothed tables together.

```bash
for scene in 260740 260741 260742 260743 260744
do
  ra3d smooth --tracks "runs/$scene/link/trajectory3d.parquet" \
    --output "runs/$scene/smoothed.parquet" || exit 1
done
cp -n examples/phase-training.yaml runs/phase-training.yaml
ra3d prepare-training --project runs/phase-training.yaml --trajectory-only \
  --cpu-threads 5 --output runs/phase-prepared
```

Each `mapping.parquet` comes from the audit of the corresponding raw tracks. It relates a linked ID to a simulated particle at a particular frame. Recreate this mapping after relinking. Reusing it from the old tracks can silently assign the wrong parent. Each `collision_events.parquet` supplies the complete event truth for that scene. In an experimental project replace both the synthetic identities and the truth with independently verified measurements. See [training on your own data](trajectory-only.md#train-on-your-own-measurements).

## Fit three models with the same training data

The following commands use the same prepared first-stage and static scores. The first uses the standard 60 event inputs. The second adds raw-track motion and continuation evidence. The third uses the same extended inputs and reduces the rows evaluated by the 77-feature stage at inference.

```bash
ra3d train-track-model --prepared runs/phase-prepared --validate \
  --cpu-threads 5 --output models/phase-standard
ra3d train-track-model --prepared runs/phase-prepared --validate --extended-motion \
  --cpu-threads 4 --output models/phase-extended
ra3d train-track-model --prepared runs/phase-prepared --validate --extended-motion \
  --fast-screen --cpu-threads 4 --output models/phase-fast
```

The fitted files are `trajectory.skops` and `trajectory.json` in each model directory. Load only trusted model files. The manifest records the input hashes and scene IDs. With `--validate` it also contains `development_conditional_on_prepared_static_scores.trajectory`. Its `first_at_90.threshold` is one possible cutoff chosen on the development set. Record it before opening the final event labels. Changing the track recipe or the model changes the score scale.

## Interpret development results

The comparison pools 10,000 truth events. Each scene receives screening scores and coordinate corrections fitted on other development scenes. For the reported event scores the final classifier also leaves out the scene being scored. The cached earlier fits overlap across folds. Use these results to select a model. Report final performance on a separate acquisition excluded from every fit and selection step.

| Event classifier and screening | Proposals | Maximum recall | Event AP | Maximum F1 | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 149,859 | 96.97% | 0.94169 | 0.91689 | 9,781 |
| Extended | 149,859 | 96.97% | 0.94394 | 0.92016 | 9,645 |
| Extended with fast screen | 151,233 | 97.05% | 0.94417 | 0.91996 | 9,660 |

The extended classifier raised AP on all five scenes with the same proposals. The fast screen retained 1,086,692 of 2,381,219 shortlisted rows across the five folds. Its 0.00023 AP difference relative to the extended fit was small and varied in sign across scenes. At 90% recall it needed 15 additional reviews. Removing rows can introduce gaps in the sequence of observations for a track pair. This can split a temporal group and produce more event proposals even as the static stage processes fewer rows.

In a separate comparison using the **original released tracks and scores**, the standard and extended event classifiers reached conditional development AP of 0.91850 and 0.92160 respectively. The difference between those values and the updated-track results includes a change in reconstruction range, particle estimation, linking, training labels and fitting of the early classifiers. It cannot be attributed to the updated HoloD3 weights alone.

## Refit each stage for an omitted scene

The quick comparison above reuses scores prepared across the full development set. For a more stringent check, [leave one entire scene out](../examples/cross_validate_tracks.py) before preparing **any** training data. This takes at least four independent training scenes. A scene declared as `validation` stays out of this procedure entirely.

```bash
python examples/cross_validate_tracks.py --project runs/phase-training.yaml \
  --models standard fast refined-fast --cpu-threads 4 --output runs/outer
```

The script creates a fresh project in each `hold-<scene>` directory. It fits all classifiers and coordinate regressors on the remaining scenes, chooses a cutoff using the inner development scores and then runs inference on the omitted tracks. The three recipes above use the standard detector, the extended detector with fast screening, and the same fast screen with [additional coordinate refinement](trajectory-only.md#refine-event-time-and-position). Models in one fold can share that fold's prepared tables. Models in different folds never share a fitted stage.

Read `summary.json` after all folds finish. The main AP pools the predictions while preventing matches across scenes. `first_at_90` describes the pooled curve after scoring. `locked` instead applies the cutoff learned without each omitted scene and pools the resulting counts. It is null if any inner fit failed to reach 90% recall. The `strict_3d` sensitivity check requires agreement within two frames, 100 µm in XY and 500 µm in depth. It is a different metric from the published AP.

For a single fold, append `--hold-out 260740` to the command. Use each training ID once, then run the same command with `--summarize-only` to pool the completed directories. The script checks the project, truth and prediction hashes before pooling. It retains intermediate feature tables and models for inspection. Plan for multiple copies of the prepared data. Check for overlapping recordings or duplicate inputs first. Distinct filenames alone cannot prove that scenes are independent.

This test measures sensitivity to refitting the pipeline on fewer scenes. The five scenes were used to develop the algorithms, so keep a separate final evaluation even after running every outer fold.

## Time both models on identical inputs

The [benchmark script](../examples/benchmark_tracks.py) performs a warm-up run of each model and then alternates the order of each pair. Every pass reloads the model and the two input tables and writes a temporary review directory. The script checks the input and model hashes and requires identical prediction CSVs across repeated passes of each model. It retains the timing report and removes only its own temporary directories.

```bash
python examples/benchmark_tracks.py --scene-id 260740 \
  --tracks runs/260740/smoothed.parquet \
  --candidate-tracks runs/260740/link/trajectory3d.parquet \
  --reference models/phase-extended --alternative models/phase-fast \
  --cpu-threads 4 --repeats 4 --output runs/phase-timing.json
```

Wall time covers the call to `infer_tracks`, including output. Compute time covers the in-memory detector. The ratios divide the reference median by the alternative median. Neither timer includes interpreter startup, detection, linking, smoothing, training, accuracy evaluation or directory cleanup. The benchmark reads no truth labels.

On development scene 260740 the extended detector processed 479,626 shortlisted rows at the static stage. The fast detector processed 217,933. The two fits wrote 30,007 and 30,266 proposals respectively. These are deployment runs on a training scene for timing. The earlier accuracy table uses fold-specific fits, so the proposal counts differ.

| Four timed runs per model, CPU limit 4 | Extended | Extended with fast screen |
| --- | ---: | ---: |
| Median wall time | 11.89 s | 9.09 s |
| Wall time range | 10.29–12.45 s | 8.45–10.04 s |
| Median in-memory compute time | 10.36 s | 7.57 s |

Median wall time fell by 23.6% on this scene. The host used an Intel Core i7-14700K and ran other workloads concurrently. The [development record](phase-development.json) includes the timing of each run, software versions, input and model hashes, per-scene AP and operating thresholds. These measurements are specific to this host and scene.

## Run a new scene

Use a fresh directory for each scene. Confirm the physical units before passing the trajectories to RA3D.

```bash
ra3d infer-tracks --model models/phase-fast --scene-id 42 \
  --candidate-tracks runs/42/link/trajectory3d.parquet \
  --tracks runs/42/smoothed.parquet --pixel-pitch-um 10 --slice-spacing-um 100 \
  --fps 4000 --image-size-px 1024 --cpu-threads 4 --output runs/42/collisions
ra3d review --run runs/42/collisions
```

Use [the event evaluation protocol](performance.md#evaluation-rules) when exhaustive event labels are available. The primary AP ignores axial position and particle identity. Inspect depth error and track continuity separately if your application requires those quantities.
