# Train RA3D on the updated HoloD3 tracks

This recipe rebuilds the CPU collision detector on five synthetic scenes measured with the phase-overlap model. Use it to compare an existing detector with a new fit after changing the particle measurements or track splitting. If you already have weights and want to score your own tracks, start with [trajectory inference](trajectory-only.md#start-with-a-fitted-model). See [the independent test](performance.md) for the comparison on published tracks.

If using old weights directly, [check the depth origin](depth-alignment.md). A detector fitted on the new setup already learns the offset to its event labels.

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

If the paired holograms are also available, the [full image and event training guide](image-training.md) shows how to reuse the same tracks and identity mappings with the image-based detector.

The same project also supports a [separate two-parent and child detector](triplets.md#train-and-validate) trained directly from the raw linked observations. It does not require the prepared screening scores. For the [two-stage triplet model](triplet-motion.md#refit-without-sharing-recordings-between-stages), the inner folds omit both the outer evaluation recording and the recording supplying training scores.

## Fit a detector for your tracks

To reproduce the context classifier in the five-model outer comparison below, run the following command after preparation. The [event context model](trajectory-only.md#rank-corrected-events-using-nearby-alternatives) first estimates contact time and position, then checks nearby alternatives. This choice is preliminary until it has been evaluated on independent recordings.

```bash
ra3d train-track-model --prepared runs/phase-prepared --validate --event-context \
  --fast-screen --cpu-threads 4 --output models/phase-context
```

Continue to [inference on a new scene](#run-a-new-scene) if you only need this model. The [contact timing extension](contact-timing.md) uses the same preparation and adds information about the transition from parent to child. Fit it with the following command. Its `timing-fast` results are included in the outer validation below.

```bash
ra3d train-track-model --prepared runs/phase-prepared --validate --contact-timing \
  --fast-screen --cpu-threads 4 --output models/phase-timing
```

### Optional comparison models

All five commands below reuse the same preparation. The first fits the standard 60-input classifier. The next two add motion and continuation evidence from the raw tracks. The last two add [coordinate refinement](trajectory-only.md#refine-event-time-and-position). The fast screen limits the number of rows reaching the 77-feature classifier.

```bash
ra3d train-track-model --prepared runs/phase-prepared --validate \
  --cpu-threads 5 --output models/phase-standard
ra3d train-track-model --prepared runs/phase-prepared --validate --extended-motion \
  --cpu-threads 4 --output models/phase-extended
ra3d train-track-model --prepared runs/phase-prepared --validate --extended-motion \
  --fast-screen --cpu-threads 4 --output models/phase-fast
ra3d train-track-model --prepared runs/phase-prepared --validate --refine-events \
  --cpu-threads 4 --output models/phase-refined-full
ra3d train-track-model --prepared runs/phase-prepared --validate --refine-events \
  --fast-screen --cpu-threads 4 --output models/phase-refined
```

The fitted files are `trajectory.skops` and `trajectory.json` in each model directory. Load only trusted model files. The manifest records the input hashes and scene IDs. With `--validate` it also contains `development_conditional_on_prepared_static_scores.trajectory`. Its `first_at_90.threshold` is one possible cutoff chosen on the development set. Record it before opening the final event labels. Changing the track recipe or the model changes the score scale.

## Interpret development results

The comparison pools 10,000 truth events. Each scene receives screening scores and coordinate corrections fitted on other development scenes. For the reported event scores the final classifier also leaves out the scene being scored. The cached earlier fits overlap across folds. Use these results to select a model. Report final performance on a separate acquisition excluded from every fit and selection step.

| Event classifier and screening | Proposals | Maximum recall | Event AP | Maximum F1 | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 149,859 | 96.97% | 0.94169 | 0.91689 | 9,781 |
| Extended | 149,859 | 96.97% | 0.94394 | 0.92016 | 9,645 |
| Extended with fast screen | 151,233 | 97.05% | 0.94417 | 0.91996 | 9,660 |
| Refined | 149,859 | 97.94% | 0.95806 | 0.93445 | 9,265 |
| Refined with fast screen | 151,233 | 97.87% | 0.95749 | 0.93358 | 9,299 |
| Refined with fast screen and event context | 151,233 | 97.87% | 0.96012 | 0.93928 | 9,192 |

The extended classifier raised AP on all five scenes with the same proposals. The fast screen retained 1,086,692 of 2,381,219 shortlisted rows across the five folds. Its 0.00023 AP difference relative to the extended fit was small and varied in sign across scenes. At 90% recall it needed 15 additional reviews. Removing rows can introduce gaps in the sequence of observations for a track pair. This can split a temporal group and produce more event proposals even as the static stage processes fewer rows.

In a separate comparison using the **original released tracks and scores**, the standard model reached conditional development AP of 0.91850, the extended model 0.92160, refinement with fast screening 0.93647 and the same model with event context 0.93881. The difference between those values and the updated-track results includes a change in reconstruction range, particle estimation, linking, training labels and fitting of the early classifiers. It cannot be attributed to the updated HoloD3 weights alone.

## How accurately are events located?

With fast screening held fixed, refinement reduced unmatched reviews from **660 to 299** at 9,000 matched events. Both classifiers ranked the same 151,233 candidate IDs. The refined model changes their estimated positions, times and scores. It also uses more motion features. These results measure the combined effect.

To check localization beyond the paper's projected-XY criterion, require errors of at most two frames, 100 µm in XY and 500 µm in Z, all at once. Apply each model's original 90% cutoff without adapting it to the tighter limits. [Evaluation commands](performance.md#check-a-fixed-cutoff-and-localize-events-in-3d) show how to change the tolerances.

| Five synthetic development scenes | Extended with fast screen | Refined with fast screen |
| --- | ---: | ---: |
| AP with all three limits | 0.72993 | 0.78946 |
| Matches with all three limits out of 10,000 truth events | 7,419 | 7,854 |
| Mean absolute time error, frames | 0.622 | 0.562 |
| Mean XY distance, µm | 47.80 | 36.93 |
| Mean absolute depth error, µm | 300.16 | 236.27 |
| Median absolute depth error, µm | 17.25 | 11.65 |

The error rows compare the **8,797 common assignments** under the primary projected-XY rule. At each model's 90% cutoff, retain a pair only when the scene, candidate ID and matched truth row agree across both models. These are selected matches, so the errors exclude missed collisions. The large gap between mean and median depth errors reflects occasional large depth discrepancies. The primary matching rule places no limit on depth.

The [refinement record](phase-refinement.json) includes per-scene AP, model hashes, operating points, error quantiles and times. The original fits preceded a correction that limits extrapolated event times to observed frames. For the refined fast model we checked the bounded times against all five scenes. Ten of 151,233 proposals changed time, with identical classification labels, primary AP and cutoff. The table above uses bounded times for that model. The dense and published-track fits in the previous section retain their original timing convention.

## How many duplicate reviews remain?

Adding event context to the refined fast detector raised conditional AP on all five scenes. Across 10,000 prescribed collisions, the two models assigned exactly the same coordinates and proposal IDs. Only their final scores and review order changed. To isolate the two feature groups we also fitted versions with just one of the groups enabled. Each comparison used the first score cutoff reaching 9,000 accepted matches.

| Additional classifier inputs | Primary AP | Strict 3D AP | Duplicates | Outside the matching limits | Total reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0.95749 | 0.78946 | 83 | 216 | 9,299 |
| 46 contact checks | 0.95794 | 0.78985 | 81 | 191 | 9,272 |
| 15 comparisons with nearby events | 0.95958 | 0.78799 | 29 | 192 | 9,221 |
| Both groups | 0.96012 | 0.79004 | 26 | 166 | 9,192 |

A duplicate is an unmatched proposal within the primary time and XY limits of a truth event already assigned to another proposal. The other unmatched proposals fall outside the limits of every truth event. Including both feature groups saved **107 reviews** at the same recall. Of those, 57 came from fewer duplicates. The small change in strict 3D AP comes entirely from ranking because this stage keeps the same event locations.

The [per-scene record](phase-context.json) gives the operating thresholds and the [implementation](../src/ra3d/event_context.py) defines both feature groups. The two single-group runs are development experiments. The public option `--event-context` always adds both groups. To reproduce the main comparison use `--refine-events --fast-screen` for the first row and `--event-context --fast-screen` for the last.

## Refit each stage for an omitted scene

The quick comparison above reuses scores prepared across the full development set. For a more stringent check, [leave one entire scene out](../examples/cross_validate_tracks.py) before preparing **any** training data. This takes at least four independent training scenes. A scene declared as `validation` stays out of this procedure entirely.

```bash
python examples/cross_validate_tracks.py --project runs/phase-training.yaml \
  --models standard fast refined-fast context-fast timing-fast --cpu-threads 4 --output runs/outer
```

The script creates a fresh project in each `hold-<scene>` directory. It fits all classifiers and coordinate regressors on the remaining scenes, chooses a cutoff using the inner development scores and then runs inference on the omitted tracks. The five recipes test standard ranking, extended motion with fast screening, coordinate refinement, event context and contact timing in that order. Models in one fold can share that fold's prepared tables. Models in different folds never share a fitted stage.

Read `summary.json` after all folds finish. The main AP pools the predictions while preventing matches across scenes. `first_at_90` describes the pooled curve after scoring. `locked` instead applies the cutoff learned without each omitted scene and pools the resulting counts. It is null if any inner fit failed to reach 90% recall. The `strict_3d` sensitivity check requires agreement within two frames, 100 µm in XY and 500 µm in depth. It is a different metric from the published AP.

For a single fold, append `--hold-out 260740` to the command. Use each training ID once, then run the same command with `--summarize-only` to pool the completed directories. The script checks the project, truth and prediction hashes before pooling. It retains intermediate feature tables and models for inspection. Plan for multiple copies of the prepared data. Check for overlapping recordings or duplicate inputs first. Distinct filenames alone cannot prove that scenes are independent.

This test measures sensitivity to refitting the pipeline on fewer scenes. The five scenes were used to develop the algorithms, so keep a separate final evaluation even after running every outer fold.

### Results after refitting all collision stages

We measured 30,000 image pairs using the calibrated HoloD3 configuration. Each of five recordings contained 2,000 prescribed collisions. For each omitted recording we rebuilt the early screen, static classifier, offset regressors and final event model on the other four. For the three most detailed models we also refitted the second set of coordinate regressors. **Each scene was scored once per recipe without using its own annotations in the fit or threshold selection.** The same scene-specific HoloD3 measurements and tracks were used across recipes.

| Recipe | Pooled projected AP | Best F1 | Strict 3D AP | Reviews at 9,000 matches |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.94247 | 0.91572 | 0.72585 | 9,801 |
| Fast screen with extended motion | 0.94458 | 0.92005 | 0.72645 | 9,682 |
| Fast screen and coordinate refinement | 0.95741 | 0.93312 | 0.78514 | 9,300 |
| Fast screen, refinement and context | 0.96011 | 0.93732 | 0.78586 | 9,216 |
| Fast screen, context and contact timing | 0.96201 | 0.93986 | 0.80423 | 9,185 |

The last column describes the first point on each pooled curve reaching 90% recall. The context model saved 585 reviews relative to the standard model at this point. Refinement and context used identical locations for all 151,239 proposals. Reordering those proposals saved 84 reviews. Adding contact timing changed both locations and scores. That model needed 31 fewer reviews than the context model.

**Applying the thresholds chosen before scoring each omitted recording** gives the following operational comparison. For each model and fold we selected the first threshold reaching 90% recall on the four training scenes, then applied that threshold to the omitted recording. The counts below sum the five resulting lists. Because recall can drift, the counts differ from the pooled-curve comparison.

| Recipe | Reviews | Matched | Unmatched | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 9,941 | 9,025 | 916 | 90.79% | 90.25% |
| Fast screen with extended motion | 9,720 | 9,020 | 700 | 92.80% | 90.20% |
| Fast screen and coordinate refinement | 9,392 | 9,039 | 353 | 96.24% | 90.39% |
| Fast screen, refinement and context | 9,282 | 9,034 | 248 | 97.33% | 90.34% |
| Fast screen, context and contact timing | 9,223 | 9,023 | 200 | 97.83% | 90.23% |

At these cutoffs, context gave nine more matches and 668 fewer unmatched proposals than the standard model. Compared with refinement alone it reduced the number of unmatched proposals by 105 at the cost of five matches. Adding contact timing removed a further 48 unmatched proposals and lost 11 matches. Use a separate threshold for each fitted model.

| Omitted scene | Standard AP | Refined AP | Context AP | Context cutoff from training | Observed recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260740 | 0.94594 | 0.95658 | 0.95918 | 0.51073 | 90.10% |
| 260741 | 0.94782 | 0.96588 | 0.96844 | 0.50671 | 91.60% |
| 260742 | 0.94000 | 0.95040 | 0.95350 | 0.52148 | 89.10% |
| 260743 | 0.93823 | 0.95581 | 0.95799 | 0.51850 | 90.25% |
| 260744 | 0.94115 | 0.95867 | 0.96161 | 0.51173 | 90.65% |

Context improved AP over refinement alone in all five folds, by 0.00218 to 0.00311. One scene fell short of the 90% recall target. The displayed cutoffs are rounded. See the [full thresholds, per-fold counts, hashes and metrics](phase-outer.json). Treat the five scenes as development evidence because we used them to design the model and the training subsets overlap. This comparison includes neither a new experimental acquisition nor the separate terminal simulation.

The timing model improved AP over context alone in each fold. Its recalls were 90.00%, 91.55%, 88.55%, 90.30% and 90.75% in the same order as the table. For an additional position check, [project the parent and child paths](event-projection.md#compare-on-five-omitted-recordings) using these saved runs. The projected version raised strict AP from 0.80423 to 0.82412 with unchanged scores and times.

## Fit smaller screening models

To try a shorter early classifier, start with a fresh training directory. The option applies to trajectory-only training. It sets both the 24-input screen and the 77-input static classifier to 128 boosting iterations at learning rate 0.10 in every training fold and the deployed model. The default uses 350 iterations at 0.045. The final event classifier and coordinate fits keep their own settings.

```bash
ra3d prepare-training --project runs/phase-training.yaml --trajectory-only \
  --fewer-trees --cpu-threads 4 --output runs/phase-short
ra3d train-track-model --prepared runs/phase-short --contact-timing \
  --fast-screen --validate --cpu-threads 4 --output models/phase-short
```

The preparation records the settings so the training command uses them automatically. For a comparison on omitted recordings, append `--fewer-trees` to the outer validation command and choose a fresh output directory. Training different screens changes the proposals and the score scale. Compare accuracy, review count and inference time before adopting a shorter model.

### What changes with fewer trees?

On five calibrated HoloD3 recordings we omitted each scene in turn, rebuilding **all collision stages** on the other four. Both models used contact timing and the fast screen. The denominator is 10,000 prescribed coalescences. The shorter screens processed the same candidate pool and produced 544 more event proposals. Projected AP increased on two recordings and decreased on three.

| Screening iterations per classifier | Proposals | Projected AP | Strict AP | Reviews for 9,000 matches | Matches at training cutoffs | Unmatched at training cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 350 | 151,239 | 0.96201 | 0.80423 | 9,185 | 9,023 | 200 |
| 128 | 151,783 | 0.96100 | 0.79689 | 9,206 | 9,013 | 216 |
| 350 with [position projection and XY blending](event-projection.md) | 151,239 | 0.96256 | 0.82412 | 9,176 | 9,029 | 194 |
| 128 with position projection and XY blending | 151,783 | 0.96129 | 0.81752 | 9,204 | 9,015 | 214 |

For the review budget column we located the first point on the pooled curve that met the target. For the final two columns each fold used its own training-only cutoff unchanged, including after projection. In this comparison the shorter CPU model saved time at a small cost in recall and review burden. If preserving the original scores matters and a GPU is available, keep the 350-iteration fit and try [CUDA tree scoring](performance.md#score-tree-ensembles-on-a-gpu).

## Time both models on identical inputs

The [benchmark script](../examples/benchmark_tracks.py) performs a warm-up run of each model and then alternates the order of each pair. Every pass reloads the model and the two input tables and writes a temporary review directory. The script checks the input and model hashes and requires identical predictions across repeated passes of each model. It retains the timing report and removes only its own temporary directories. Use the [compact options](review-speed.md) to skip the review tracks and CSV on either side.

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

A separate four-pair run compared the same extended model with the refined fast detector. To repeat it, use `--alternative models/phase-refined` and a fresh output path. Median wall times on scene 260740 were **10.20 s and 8.89 s** respectively, a 12.8% reduction including file I/O. This comparison combines screening and refinement. It predates the frame-range check. Compare models within a paired run because concurrent work changes the absolute time.

### Processing time for the contact timing detector

On scene 260740 we compared three pairs of deployment models using the same 1,222,686 raw observations and corresponding smoothed tracks. Each comparison had a warm-up and six timed passes per model. These passes used four pinned CPU cores on an Intel Core i7-14700K. CUDA ran on an RTX 4080 SUPER. The timer includes loading weights, reading trajectories and writing results. Optional position projection was disabled.

| Paired comparison | Reference median | Alternative median | Change in wall time | In-memory medians |
| --- | ---: | ---: | ---: | ---: |
| 350 vs 128 iterations, both CPU | 8.14 s | 7.16 s | −12.0% | 6.52 → 5.73 s |
| Standard detector vs 128-iteration timing detector, both CPU | 8.09 s | 7.09 s | −12.3% | 6.80 → 5.65 s |
| 350 iterations, CPU vs CUDA for the early classifiers | 8.04 s | 6.55 s | −18.6% | 6.46 → 4.96 s |

The CUDA and CPU runs of the same model wrote byte-identical prediction CSVs with 30,266 proposals. The shorter model wrote 30,446. The CUDA warm-up took 7.28 s in this environment. A first installation may also spend time compiling kernels. The paired timings depend on the machine, scene and concurrent work.

For the first row, use the benchmark command above with `--reference models/phase-timing --alternative models/phase-short --repeats 6`. For the second, change the reference to `models/phase-standard`. For the third, set both model paths to `models/phase-timing` and add `--alternative-tree-device cuda:0`. Choose a new output file each time. See the [measurement record](screening-comparison.json) for individual passes, checksums, software versions, screening parameters and per-fold results.

## Run a new scene

Use a fresh directory for each scene. Confirm the physical units before passing the trajectories to RA3D.

```bash
ra3d infer-tracks --model models/phase-context --scene-id 42 \
  --candidate-tracks runs/42/link/trajectory3d.parquet \
  --tracks runs/42/smoothed.parquet --pixel-pitch-um 10 --slice-spacing-um 100 \
  --fps 4000 --image-size-px 1024 --cpu-threads 4 --output runs/42/collisions
ra3d review --run runs/42/collisions
```

Use [the event evaluation protocol](performance.md#evaluation-rules) when exhaustive event labels are available. The primary AP ignores axial position and particle identity. Inspect depth error and track continuity separately if your application requires those quantities.

## Candidate generation on ordered trajectories

When observation keys already increase strictly by track and frame, RA3D checks adjacent keys and skips a second sort. For unsorted files it checks uniqueness and sorts the observations. Median windows for survivor motion and diameter use a single integer key per track and time. This reduces repeated work for pairs that share the same track and end frame.

On scene 260740, the raw table contained 1,222,686 observations and the wide pool contained 679,700 candidates. On one CPU thread, median generation time fell from 1.409 to 1.115 seconds across four paired runs. This measures [candidate_pool](../src/ra3d/_core/batch_candidates.py) with the table already in memory. Input loading, scoring and review output are excluded. In a separate full inference pass the updated and previous implementations produced byte-identical prediction Parquet files with 30,266 proposals. See `index_benchmark` in the [measurement record](contact-timing.json) for individual times, code revisions, machine, checksums and verification counts.
