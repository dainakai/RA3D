# Collision accuracy and processing time

[Compare releases on identical inputs](releases.md) · [Explore the five recordings](https://dainakai.github.io/RA3D/comparison/)

**Using a different optical system?** Compare [nine measurements of the same synthetic particle motion](optical-benchmark.md) and [timings for scoring a physical table directly](physical-tracks.md#time-for-one-recording). The optical comparison reports recovery over the full volume and inside the common depth interval.

**Using updated HoloD3 measurements?** See the [five evaluation recordings](validation-results.md) for strict 3D accuracy, review counts, identity checks and timings. The [same-image comparison](validation-inputs.md) separates the impact of the new measurement pipeline from moving the first reconstruction plane. The historical measurements and development experiments below have their own evaluation rules.

[First run](getting-started.md) · [Model details](algorithm.md) · [Feature definitions](features.md) · [Paper reproduction](reproduction.md) · [Numerical results](performance.json)

For inference without holograms, see the [trajectory-only detector and its end-to-end timing from tracks](trajectory-only.md). The [five-scene HoloD3 comparison](tracking-results.md) covers depth, diameter and identity retention.

The [updated HoloD3 training comparison](phase-training.md) reports conditional development scores for six trajectory models and explains how to benchmark them on identical observation tables. The [outer-fold comparison](phase-training.md#results-after-refitting-all-collision-stages) measures five recipes after refitting every collision stage with one recording omitted, including performance at thresholds chosen before scoring that recording.

For image-based proposals with **both raw and smoothed tracks**, see the [second coordinate correction and context classifier](image-context.md). The [full refit comparison](image-training.md#what-do-images-add-after-refitting) measures the effect of image evidence on the same five recordings, with and without triplets. The [earlier conditional comparison](image-training.md#how-much-does-reranking-change-the-review-list) isolates coordinate correction and reranking on prepared proposals. The comparison below covers the score-only motion model.

For a direct comparison of localization errors on the same proposals, see [contact timing](contact-timing.md#measure-time-error-on-identical-events). The associated [development record](contact-timing.json) separates released image proposals, released tracks and updated HoloD3 tracks.

To compare two detectors that produce different proposals, [measure time, XY and depth errors on the mergers both detected](choose-detector.md#how-close-were-the-estimated-contacts). The example retains large axial errors by using the projected assignment.

The [position audit](event-projection.md#position-errors-for-the-same-physical-events) reports XY and depth errors before and after extrapolating incoming and outgoing tracks. It also counts errors greater than 500 µm and 10 mm.

The [recall breakdown by parent diameter](recall-by-size.md) includes missed events with no usable tracks. It shows how many additional matches become possible when every proposal is reviewed.

See [learned contact corrections](triplet-offsets.md#what-changed-on-five-development-recordings) for strict 3D accuracy and [numeric export](triplet-offsets.md#time-from-linked-tracks-to-review-files) for CPU timing with identical predictions.

When the child appears late, [a second motion verifier](triplet-delays.md#what-changed-in-development) increased strict matches in 10,000 reviews from 9,570 to 9,585 on five synthetic recordings. Under the combined measurement perturbations the count rose from 9,143 to 9,192.

With all five measurement changes, [rescoring plausible triplets before motion fitting](triplet-rescorer.md#compare-at-a-fixed-review-budget) raised strict matches from 9,192 to 9,248 in 10,000 reviews on the same draw. The second classifier increased processing time on the original tracks and reduced it under the full set of changes in a [paired CPU comparison](triplet-rescorer.md#processing-time).

Use the [combined ranking guide](triplet-ranking.md) to choose a weight and evaluate both detectors at a fixed review budget.

If you need access to competing locations, [keeping both estimates](alternative-positions.md) raised strict AP on five development recordings from 0.97225 to 0.97917 at weight 0.2. The full queue grew from 151,586 to 177,780 proposals. Check results at your own review limit before using the longer list.

The [triplet comparison](triplets.md#accuracy-and-speed) measures an independent search for a child observation. It includes the review budget, strict localization and processing time for each detector alone and for their combined ranking. See [verified triplets](triplet-motion.md#development-results) for the effect of a second motion classifier on review counts, identity agreement and exact-frame matches.

The [measurement stress test](triplet-robustness.md#which-measurement-errors-mattered) separates the effects of missing observations, broken tracks, position uncertainty and diameter variation. It also compares review counts when the augmented verifier runs alone or with the trajectory model.

The [three-way collision comparison](triplet-inputs.md) separates a change in HoloD3 measurements from a change in the trained detector. It reports how many contacts each method gains and loses inside and beyond the original depth range.

The [optional onset classifier](triplet-onset.md#accuracy-and-cost) revised 43 of 10,000 proposed contacts on five synthetic development recordings. Nine more fell within the strict 3D tolerances and two fell outside. The timing table includes the cost of the extra pass and writing review files.

## What the motion model changes

On a synthetic sequence with 2,000 prescribed coalescences, reaching 1,800 correct matches required inspecting **2,138 proposals** after motion reranking, down from **2,350**. The two lists contain the same events. The extra model uses the measured paths before and after a proposed encounter to change their order. It leaves the estimated event time and position intact.

| Synthetic test scene 260745 | Published 3D model | With motion reranking |
| --- | ---: | ---: |
| Event average precision (AP) | 0.91713 | **0.93209** |
| Maximum F1 over the curve | 0.87793 | **0.90103** |
| Precision at first reaching 80% recall | 95.98% | **98.46%** |
| Unmatched proposals at 80% recall | 67 | **25** |
| Precision at first reaching 90% recall | 76.60% | **84.19%** |
| Unmatched proposals at 90% recall | 550 | **338** |
| Recall attainable with every proposal | 96.90% | 96.90% |
| Total proposals | 26,604 | 26,604 |

These comparisons use the **released RA3D measurements and tracks**. The gain isolates the ranking change. A separate run started at the 260,123 published 92-feature rows, recomputed the full classifier ensemble, attention, event selection and coordinate correction, and obtained the same AP and F1 values. No upstream image or particle measurements were regenerated for this table.

**Scope.** This is one independent synthetic sequence of 6,000 frames. It has 1,000 coverage events and 1,000 events sampled according to an empirical frequency model. Performance depends on that mixture, the optics and the tracking conditions. These numbers do not establish real-experiment recall, particle identity accuracy, axial localization accuracy or a physical collision rate. Switching to [phase-overlap estimates](upstream.md) changes the input distribution and requires new evaluation.

### Evaluation rules

At each score threshold RA3D counts a maximum one-to-one matching between proposals and truth within the same scene. A match requires an absolute time difference of at most five frames and Euclidean XY distance of at most 350 µm. Depth and track identity are unconstrained. Equal scores enter together. Precision divides matches by proposals above or at the threshold, and recall divides them by all prescribed events. AP integrates the upper precision envelope over increments in recall.

The precision rows use the **first** threshold reaching the named recall. False positives there are the retained proposals minus matches. Maximum F1 and the recall operating points describe the test curve. For deployment, choose a cutoff on independent development scenes with comparable experimental conditions. Reusing a paper percentile cutoff on the new scores will change the operating point. Neither score is calibrated to the collision prevalence of a new experiment.

### Choose a cutoff before reviewing the test

For a fixed-cutoff check, take the first threshold reaching 90% recall on each model's pooled development curve. Apply that exact threshold to its corresponding independent test predictions without readjusting it. Here are the results, with cutoffs displayed to six decimals. The full values are in [performance.json](performance.json).

| Ranking | Development cutoff | Retained test proposals | Matched / 2,000 | Test precision | Test recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper | 0.885509 | 2,554 | 1,825 | 71.46% | 91.25% |
| Motion | 0.118394 | 2,256 | 1,823 | 80.81% | 91.15% |

The motion model reaches nearly the same recall while presenting 298 fewer proposals. These cutoffs are specific to this simulated population. Recalculate them for your own deployment. The threshold chosen from a development curve need not appear among the test scores. To reproduce the count, take the last row of the test precision–recall table whose threshold is at least the development cutoff.

### Check a fixed cutoff and localize events in 3D

Use a scene with complete labels. The following example starts from [trajectory predictions on the released validation scene](trajectory-only.md#evaluate-a-complete-held-out-scene). It reads the cutoff from the standard trajectory model trained on the released development inputs. Use the corresponding prepared-score entry when training on your own tables.

```bash
cutoff=$(python -c 'import json
m = json.load(open("models/trajectory/trajectory.json"))
print(m["development_conditional_on_released_static_scores"]["trajectory"]["first_at_90"]["threshold"])')
ra3d evaluate --predictions runs/test-tracks/predictions.parquet \
  --truth data/labels/validation/seed260745/collision_events.parquet \
  --threshold "$cutoff" --output runs/test-tracks/fixed
ra3d evaluate --predictions runs/test-tracks/predictions.parquet \
  --truth data/labels/validation/seed260745/collision_events.parquet \
  --threshold "$cutoff" --protocol 3d --frame-tolerance 2 \
  --xy-tolerance-um 100 --z-tolerance-um 500 --output runs/test-tracks/strict
```

Each run saves the full curve in `pr.parquet`. In `metrics.json`, `event_ap` integrates the entire curve and `locked` counts proposals with scores at least as high as the specified cutoff. If none qualify, precision is undefined and stored as `null`. If the training curve never reached 90% recall, `first_at_90` is null. Choose an attainable target on development data before using the test scene.

The second command measures localization under tighter limits. It requires depth on both tables and tests all three tolerances together. The default `--protocol 3d` uses five frames, 350 µm in XY and 15,000 µm in depth. Always state the limits. Training with `train-track-model --validate` reports the two-frame, 100 µm XY and 500 µm depth check in `trajectory.strict_3d` alongside the main development AP.

When combining recordings, add the same integer scene column to the prediction and truth tables and pass its name with `--scene-column`. RA3D pools scores while matching each scene separately. Scenes with only predictions or only truth still contribute to the counts. Without this option supply one recording per evaluation. RA3D checks for multiple IDs in `synth_seed` and `scene_id` when present.

### How many collisions can I find in a fixed number of reviews?

Set one or more review limits on the same evaluation command. RA3D counts the highest-scoring complete groups that fit within each limit. The limits apply to the entire input, including when you pool several recordings with `--scene-column`. To allocate a fixed number of reviews to each recording, run the command separately for each one.

```bash
ra3d evaluate --predictions models/triplets-offsets/folds/scene260740.parquet \
  --truth data/labels/train/seed260740/collision_events.parquet \
  --review-budget 1800 2000 --protocol 3d --frame-tolerance 2 \
  --xy-tolerance-um 100 --z-tolerance-um 500 --output runs/260740/review-limits
```

The example uses the [v4 model with saved development folds](triplet-offsets.md#train-and-check-the-model) and exhaustive annotations. The model that produced those predictions excluded recording 260740. Of its 2,000 annotated mergers, the first 1,800 proposals matched 1,795 under the strict 3D limits. Increasing the budget to 2,000 matched 1,914. These counts describe a single synthetic development recording.

In `metrics.json`, each `review_budgets` entry contains the requested limit, number reviewed (`predicted_events`), one-to-one matches, unmatched proposals, recall, precision and F1. The `threshold` is the lowest included score. You can combine this option with `--threshold` to check a score cutoff chosen on earlier recordings.

Equal scores stay together. For example, if 98 proposals fit and the next three share a score, a budget of 100 includes 98 proposals. The output gives `unused=2` and `next_group_size=3`. If no group fits, precision and threshold are null. If every group fits, `next_group_size` is zero. A score threshold at a fixed review limit can change between recordings.

### Measure false positives on a recording without mergers

Use `ra3d negative-control` on a **single recording independently verified to contain zero mergers**. An unlabeled recording or a partially reviewed file cannot establish this. For a synthetic control, follow the [scene generation recipe](simulation.md#regenerate-a-paper-scene) with a fresh seed and output directory. Set `--target-planned-collisions 0`, retain `--disable-natural-collisions` and omit the four `--half-mixture-` options. Verify that `metadata/generated_summary.json` records zero events. Keep the header of `labels/collision_events.csv`, including `frame`.

After rendering and processing the control with the same settings as the other recordings, use the cutoffs selected on development data. The two example cutoffs below only illustrate the syntax.

```bash
ra3d negative-control --predictions runs/control/predictions.parquet \
  --truth runs/synthetic-control/labels/collision_events.csv \
  --first-frame 0 --frames 6000 --threshold 0.5 0.9 \
  --output runs/control/negative-control.json
```

Supply the **total number of recorded frames**, including frames with no predictions. If frame numbers start at 1, set `--first-frame 1`. The command checks that every proposed event is in range and that the annotation table has no event rows. It cannot verify the completeness of your annotations.

For each inclusive threshold, `operating_points` gives the number of unmatched proposals, the number of distinct frames containing them and the number of reviews per 1,000 recorded frames. For instance, three proposals in two frames of a 6,000-frame control give 0.5 reviews per 1,000 frames. This measures the burden of false detections, with no normalization by the number of particles. Recall and AP are undefined when the whole reference set contains no events. To include a negative recording alongside labeled mergers in [pooled evaluation](#check-a-fixed-cutoff-and-localize-events-in-3d), preserve its scene ID in every proposal.

#### What happened with no prescribed mergers?

We generated a control with 200 nominal particles for 6,000 frames at 4,000 frames/s. We disabled natural mergers and prescribed none. The simulation still allowed crossings and image overlaps. We used HoloD3 at revision `f5d48dc` with `phase-overlap-i56`, YOLO and rim corrections. The first plane and event origin were both 74,900 µm. Linker `633c182` with split depth repair produced 1,217,288 linked observations. The [trajectory model](contact-timing.md) also received the automatically smoothed table.

**Each detector kept its own cutoff from the five original development recordings.** Before processing this control, we selected the highest score cutoff that recovered 9,000 of 10,000 projected events in the pooled predictions from fits that omitted each recording. We then used the five-recording fits on the control. The [numerical record](negative-control.json) gives the full precision cutoffs, counts, settings and input hashes.

| Detector | Development cutoff, rounded | Highest score on control | False proposals in 6,000 frames | Distinct flagged frames |
| --- | ---: | ---: | ---: | ---: |
| Trajectory v6 | 0.605273 | 0.987681 | 787 | 705 |
| Triplets v4 | 0.931291 | 0.536991 | 0 | 0 |
| Combined, weight 1 | 0.995148 | 0.987681 | 0 | 0 |
| Combined, weight 0.5 | 0.985192 | 0.889008 | 0 | 0 |

The trajectory model alone would require **131.17 reviews per 1,000 frames** at its transferred cutoff. Of the 787 false proposals, 383 had projected centers within 500 µm of an image edge or outside it. The model uses ranks within each recording at an intermediate stage. High relative rank can occur even when the entire recording contains no mergers.

The cutoff matters for every method. At a common score of 0.5 the four rows would produce 831, 1, 833 and 721 false proposals respectively. The default combination retained the largest trajectory score, which fell below the higher combined cutoff. The optional v5 identity classifier preserved every v4 collision score. Filtering the review queue by particle identity is a separate decision.

This is one 1.5-second simulated control. Zero observed proposals at a particular cutoff cannot establish a zero false alarm rate. For rare collisions, check a comparable negative recording and a labeled positive recording before using the scores to count events.

#### How training ranks affect the review queue

On the same 6,000-frame control the [training reference](trajectory-only.md#use-training-ranks-when-collisions-are-rare) reduced the number of trajectory proposals above the original cutoff from **787 to 2**. That is 0.33 false proposals per 1,000 frames, with a maximum score of 0.961. This recording prompted the change, so the result describes development behavior. It cannot predict false alarm rates in other recordings.

The following comparison uses the same trajectory v6 models, raw proposals and [position projection](event-projection.md) in both columns. Each of the five recordings was omitted from every stage of fitting, including its reference. There were 151,239 proposals and 10,000 true events in total. We kept the original pooled development cutoff of 0.6052729182329136 for the count comparison.

| Measure | Recording ranks | Training ranks |
| --- | ---: | ---: |
| Projected AP | 0.96256 | 0.96267 |
| Strict 3D AP | 0.82412 | 0.82441 |
| Proposals at the cutoff | 9,176 | 9,180 |
| Projected matches at the cutoff | 9,000 | 9,004 |
| Strict 3D matches at the cutoff | 8,119 | 8,126 |
| Projected matches within 10,000 reviews | 9,315 | 9,312 |

**A smaller queue can hide missed events.** We repeated this comparison after applying the [five measurement perturbations](triplet-ranking.md#how-sensitive-is-the-ranking-to-measurement-errors) together, using seed 622913 and smoothing the modified observations again. At the original cutoff, switching to training ranks reduced the queue from 15,550 to 8,881 proposals. False proposals fell from 6,105 to 275, but projected matches also fell from 9,445 to 8,606. With the same 10,000-review budget, training ranks recovered 9,043 events compared with 8,921 for recording ranks.

Choose a cutoff on labeled data representing your instrument and collision frequency, then check it on separate recordings. The [numerical comparison](rank-reference.json) includes both matching gates, a second cutoff selected with training ranks, fold-specific cutoffs, reference checksums, earlier measurement pipelines and tests with the triplet detector.

#### What if there are a few real contacts among many candidates?

We tested the same cutoffs on another 6,000-frame synthetic recording with 100 prescribed mergers. At the original trajectory cutoff, training ranks reduced unmatched proposals from 510 to 12 and also lost seven projected matches. The combined detector with weight 0.5 and recording ranks recovered 90 mergers with one unmatched proposal. See [the fixed cutoffs, equal review budgets and evaluation commands](rare-collisions.md).

The [v6 density comparison](particle-density.md) holds the number of prescribed contacts at 100 on three different simulations. At 300 particles per frame, using training ranks reduced the trajectory queue from 1,613 to 100 at the same cutoff. Both lists contained 88 strict 3D matches.

### Training and model selection

The motion model fits a single 180-tree histogram gradient booster to 129,861 out-of-fold (OOF) proposals from scenes 260740–260744. It receives positive labels for 9,629 one-to-one matches. The input includes the original rank, competitor scores and motion evidence from the smoothed trajectories. [The feature catalog](features.md#motion-reranker-inputs) describes which observations enter each calculation. It needs no new image crops or external feature bank.

The following comparison leaves one development scene out of **reranker** fitting at a time. All folds start from the already published OOF proposals. The underlying cascade is held fixed and some underlying training sets overlap across folds. These are model-selection results, not a fully nested estimate of the entire workflow. The independent test scene was excluded from fitting and model selection.

| Development scene | Paper AP | Motion AP |
| --- | ---: | ---: |
| 260740 | 0.90908 | 0.92379 |
| 260741 | 0.91373 | 0.92743 |
| 260742 | 0.90976 | 0.92196 |
| 260743 | 0.91638 | 0.92869 |
| 260744 | 0.90701 | 0.92234 |
| All 10,000 truth events, pooled | **0.91105** | **0.92470** |

## Train and use the optional model

Use these commands from a [source installation](../README.md#install). This path needs the released 3D predictions, smoothed tracks and collision labels. It runs on a CPU. The original collision model stays in its own directory.

```bash
ra3d download --tier predictions --tier tracking --tier labels --split train --output data
ra3d train-reranker --paper-root data --output models/motion --cpu-threads 4
python examples/evaluate_reranker.py --data data --output runs/motion-development
```

Keep `models/motion/reranker.skops` and `reranker.json` together. The metadata records the training scenes, file hashes, feature order and software version. For the independent comparison use the same fitted model, without changing it after reviewing test results.

```bash
ra3d download --tier predictions --tier tracking --tier labels --split validation --output data
python examples/evaluate_reranker.py --data data --terminal-model models/motion \
  --output runs/motion-test
```

Each evaluation writes `metrics.json`, both precision–recall curves and the reranked proposals. To use the model on an existing scene, supply the complete set of corrected 3D predictions and the same smoothed tracks used for feature extraction.

```bash
ra3d rerank --predictions runs/first/predictions.parquet \
  --tracks runs/first/tracks.parquet --acquisition data/demo/acquisition.yaml \
  --model models/motion --output runs/first/motion.parquet
ra3d review --predictions runs/first/motion.parquet --tracks runs/first/tracks.parquet \
  --acquisition data/demo/acquisition.yaml --workspace runs/first/motion-review
```

Here `runs/first` is the [worked example](getting-started.md). When starting from tracks, add `--reranker models/motion` to [`ra3d infer`](custom-data.md). Read `paper_score` for the original ordering, `score` for the updated ranking and `review_rank` for the one-based position. The ID and raw and corrected coordinates survive reordering. For a released 3D file use `--score-column relation_attention_3d`. A list truncated for review is unsuitable for computing competitor scores.

## Where time is saved

For the full combination starting from unsmoothed observations, [compare one command with three separate processes](combined.md#time-the-complete-command). The single command retains intermediate tables in memory and saves the final list. Timings include process startup, smoothing, both detectors and compact output.

These are separate measurements of individual stages. Runtime for a new acquisition also includes reconstruction, detection, linking, smoothing, feature extraction, model loading and file I/O.

### Smooth linked trajectories

Use smoothing for the trajectory model or the published image cascade. Keep the original raw table for generating candidates. Standalone [triplet detection](triplet-offsets.md) takes the raw table directly and skips this stage.

```bash
ra3d smooth --tracks runs/42/link/trajectory3d.parquet \
  --cpu-threads 4 --output runs/42/smoothed.parquet
```

This runs up to four of the 24 [regularization trials](algorithm.md#measurement-and-smoothing) at once. The default is one worker. More workers use more memory for the sampled observations and intermediate fits. If you [built the CPU extension](#speed-up-inference-on-a-cpu), add `--backend native` to accumulate all polynomial products in one pass per fit iteration. Both modes keep NumPy's Cholesky solve. The default backend is `numpy`.

**Parallel depth fitting.** After parameter selection, the same thread limit applies to the full recording, including with `--selection fixed`. In each mixture iteration RA3D computes depth predictions and outlier probabilities in independent blocks of 98,304 observations. Parallel work starts at two full blocks. The sums, solves and convergence test still use the original order. The selection trials and the full fit run in separate phases. Check `selection_workers` and `fit_workers` in the smoothing report when requesting multiple threads.

| Development recording | Only trials in parallel | Trials and full fit in parallel | Time saved |
| --- | ---: | ---: | ---: |
| 260740 | 3.53 s | 2.64 s | 25.1% |
| 260748 | 3.05 s | 2.29 s | 24.8% |

These [paired measurements](smoothing-fit-timing.json) compare the native smoother in `e70cf74` with the parallel depth fit. We used four pinned cores on an Intel Core i7-14700K, one warm-up pair and four alternating timed pairs per recording. Times cover the full smoothing call on loaded raw observations. On nine synthetic development and control recordings, all **10,968,654 smoothed observations**, fitted parameters and 216 trial scores agreed exactly with the stored results. The controls include a recording with no prescribed mergers and three with 100 mergers each.

**Smoothing without a compiler.** On the NumPy path the same worker pool now accumulates weighted polynomial products for groups of complete tracks. Each worker writes separate rows of the matrices and right-hand sides. A long track can span several 98,304-observation blocks, so the next group starts only at a track boundary. The grouped sums keep the original observation order. The native backend already accumulates these products in one pass and keeps its original implementation.

| Development recording | NumPy before grouping | NumPy with whole-track groups | Time saved |
| --- | ---: | ---: | ---: |
| 260740 | 5.15 s | 3.49 s | 32.2% |
| 260748 | 3.92 s | 3.12 s | 20.4% |

The [NumPy trial record](smoothing-numpy-timing.json) compares the complete automatic smoothing call against `6f93728`. Both versions already parallelized parameter selection, depth prediction and outlier probabilities. We timed loaded inputs on four pinned cores of the same i7, with one warm-up pair and four measured pairs in alternating order per recording. All values, fit parameters and trial scores matched the same nine reference recordings exactly. To check your own data, run the benchmark below without `--backend native`.

**Updating the fit in blocks.** Each worker can calculate the next observation weights as soon as it has the outlier probabilities. It also squares the depth residuals in the same buffer used to evaluate the polynomial. RA3D reuses the total outlier probability and the previous convergence statistics. These changes apply to the trial fits and the full recording, with either backend. Each trajectory keeps the same polynomial terms and the final outlier probabilities use the updated parameters.

| Backend | Recording | Before | With the updated calculation | Time saved |
| --- | --- | ---: | ---: | ---: |
| Native | 260740 | 2.620 s | 2.347 s | 10.4% |
| Native | 260748 | 2.297 s | 2.082 s | 9.4% |
| NumPy | 260740 | 3.479 s | 3.275 s | 5.9% |
| NumPy | 260748 | 3.109 s | 2.937 s | 5.5% |

The [individual runs](smoothing-update-timing.json) compare against `c3e8958`, which already includes the earlier improvements above. Both paths used four pinned cores and automatic parameter selection. Each median covers four timed passes after one warm-up per method, alternating the order within each pair. These times include the full smoothing calculation on loaded tracks, excluding file I/O. Both backends matched the stored smoothed values, fitted parameters and all 24 trial scores on each of the nine recordings.

**Earlier comparison with the paper implementation.** The four-worker rows below parallelized only the parameter trials. The times come from an earlier set of runs.

| Automatic smoothing on 6,000 frames | Trial workers | Median time | Speedup over v0.1.1 |
| --- | ---: | ---: | ---: |
| [v0.1.1](https://github.com/dainakai/RA3D/tree/712a9df) | 1 | 17.72 s | 1.00× |
| NumPy | 1 | 9.34 s | 1.90× |
| NumPy | 4 | 6.07 s | 2.92× |
| Native | 1 | 5.42 s | 3.27× |
| Native | 4 | 3.68 s | 4.81× |

The [timing record](smoothing-timing.json) covers 1,222,686 observations on 19,902 tracks from development recording 260740. Each mode had one warm-up and six timed passes in varying order on four pinned P cores of an Intel Core i7-14700K. Other jobs ran on separate cores. Times include validation of the loaded table, automatic selection, the full depth fit, lateral filtering and velocities. They exclude file I/O, particle measurement, linking and collision detection.

The serial NumPy path reuses residuals between iterations, stores each power of time contiguously and reuses Savitzky–Golay coefficients for equal window lengths, orders and derivatives. We checked both four-worker modes against the original stored results for all five development scenes at two reconstruction origins. All 12,198,840 observation rows, fitted parameters and 240 trial scores agreed exactly on this host. The two origins use the same simulated scenes.

To check an installation, run the [smoothing benchmark](../examples/benchmark_smoothing.py). It compares the entire output table and every trial with a fresh serial NumPy fit, then reports the median and a digest of the ordered track IDs, frames, coordinates, velocities and outlier probabilities. Omit `--backend native` for a portable comparison. For a separate v0.1.1 checkout, set `PYTHONPATH` to its `src` directory and omit both execution options.

```bash
python examples/benchmark_smoothing.py --tracks runs/42/link/trajectory3d.parquet \
  --backend native --cpu-threads 4 --repeats 6 --output runs/42/smoothing-time.json
```

Read `fit.converged` and `fit.iterations` in `smoothed.smoothing.json` after calling `ra3d smooth`. Each candidate's `seconds` field measures the individual trial. Parallel trials overlap, so adding their times overstates wall time.

### Scoring an existing feature table

The timed call takes 253,120 **precomputed** candidates from scene 260740, builds 11,725 attention sets and returns 25,830 event proposals with the published 3D model. Measurements use one warm-up followed by three timed runs on a Core i7-14700K. The table reports median wall time. CPU affinity was fixed within each comparison. The baseline is [RA3D v0.1.1](https://github.com/dainakai/RA3D/tree/712a9df).

| CPU threads | Published `predict_full` | Updated `predict_full` | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 18.52 s | 9.93 s | 1.86× |
| 4 | 12.23 s | 4.85 s | 2.52× |

At four threads the updated time ranged from 4.56 to 5.58 seconds. The host also ran other work. The optional reranker is separate. On the 26,604 test proposals and their in-memory trajectories, one four-thread call took 0.35 s, excluding model loading.

Attention sets are assembled by indexed array operations. The numeric binary tree ensemble can also score fitted bins directly when the scikit-learn version and every split threshold agree with the fitted bin mapper. Other cases use the estimator's public prediction API. At each fixed thread count, both revisions produced the same digest over ordered event IDs, times, coordinates and scores. Changing the number of threads changed two scores by at most 0.0000043 in both revisions. The event order did not change.

```bash
ra3d download --tier features --scene 260740 --tier models --output data
python examples/benchmark_collision.py --model data/models/paper \
  --features data/features/train/seed260740/paper92.parquet --cpu-threads 4 --repeats 3
```

Run the same script against a second checkout by setting `PYTHONPATH` to its `src` directory before invoking Python. Keep inputs, hardware and thread count fixed, then compare `event_sha256`. The [recorded results](performance.json) include environment versions and individual timings.

### Speed up inference on a CPU

For exported triplet and trajectory models, the [portable CPU measurements](track-runtime.md#score-large-candidate-tables-on-a-cpu) cover threshold indexing and parallel motion fits. The [peak memory comparison](track-runtime.md#memory-while-preparing-candidates) shows how much RAM each backend used for the combined command, including automatic smoothing.

The optional C++ extension accelerates the first pass over triplets, the search for nearby particles and the short motion fits used by the trajectory and triplet models. It also scores eligible trees in `infer-tracks`, `infer` and `predict`. No model refit is needed. The standard installation and `--tree-device cpu` continue to use NumPy, SciPy and scikit-learn.

From the source checkout with Python 3.12, its development headers and a C++14 compiler, run the following in a POSIX shell. Rebuild the extension after changing the C++ source.

```bash
RA3D_BUILD_NATIVE=1 python -m pip install -e .
python -c "from ra3d import _native; print('Native motion fits available', hasattr(_native, 'motion_lines'))"
ra3d infer-triplets --model models/triplets-augmented \
  --tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --tree-device native --cpu-threads 4 --output runs/42/native
```

Use your own [calibration and model](triplet-robustness.md#choose-a-training-command). If the import fails, check the active Python environment and compiler output. Use `--tree-device cpu` to return to the portable path, including when the extension is installed.

| Inference on development scene 260740 | Portable CPU | Native CPU | Repeats per mode |
| --- | ---: | ---: | ---: |
| Augmented triplets, one thread | 3.04 s | 2.15 s | 4 |
| Augmented triplets, four threads | 1.87 s | 1.54 s | 8 |
| Contact timing model, four threads | 9.02 s | 8.48 s | 4 |
| Paper model, 253,120 existing feature rows, four threads | 2.90 s | 2.20 s | 4 |

These are [median times on an Intel Core i7-14700K with GCC 11.4 on Linux](native-cpu-timing.json). The first three rows alternate execution order and include model loading, reading the calibrated HoloD3 tracks and writing review files. The last row times scoring only, with all portable passes first. We excluded one warm-up per mode and interpreter startup. Other jobs ran on separate cores. Timing uses a training scene to compare implementations. It does not estimate generalization or include reconstruction or linking.

For the first three rows, the prediction CSV files matched byte for byte. Both paper runs returned the same ordered event digest. In a separate check on all five development scenes, the augmented model that excluded each scene returned exactly the same 26,541 predictions from 1,017,032 candidate triplets across both CPU modes.

**How does the search work?** Each query specifies a frame and a normalized spatial radius. Particles are indexed by frame and depth. A depth cell is wider than the largest search radius, so searching that cell and the two neighboring cells in the requested frame covers every possible hit. All points inside the search sphere reach the original physical tests, even in crowded cells. An empty or excessively sparse index falls back to SciPy. Check `audit.neighbor_search` in the triplet run's `run.json`.

The native triplet path also [prepares feature rows in parallel](triplet-offsets.md#parallel-preparation-with-a-loaded-model). On the exported v4 model, processing one loaded observation table took 0.830 s with parallel feature preparation and 1.275 s with serial preparation. Both runs used four CPU threads for search and tree scoring. A separate [child search benchmark](triplet-offsets.md#find-the-child-in-parallel) with a model that excluded the timed recording reduced loaded prediction time from 0.747 to 0.635 s. The candidate tuples and final predictions were unchanged.

The CPU kernel now follows 16 rows through a tree together. Each node stores its threshold or leaf value, the feature location and the destinations for left, right and missing values. Rows that reach a leaf stay there until all 16 finish. RA3D adds the double-precision leaf values in fitted order. Check `audit.tree_acceleration.classifiers` and, when present, `audit.tree_acceleration.regressors` in `run.json` for the actual accelerated calls.

#### Time the exported v6 models on your recording

To measure how much time and storage a self-contained review directory adds, [compare review and compact output](review-speed.md). The study also measures the native search on original, perturbed and lower-rate recordings, with the input and weights in memory.

Use the [numeric triplet export](triplet-delays.md#fit-and-run) or the [numeric trajectory export](trajectory-only.md#export-a-trajectory-model). Pass the same model twice to compare implementations. Start with existing linked tracks for triplets and supply a smoothed copy as well for the trajectory model. Adjust the scene ID, paths and optical calibration to match the recording.

```bash
python examples/benchmark_tracks.py --scene-id 42 --triplets --blend-velocity \
  --tracks runs/42/link/trajectory3d.parquet \
  --reference models/contact-delayed --alternative models/contact-delayed \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --repeats 6 --alternative-tree-device native \
  --output runs/42/triplets-cpu.json

python examples/benchmark_tracks.py --scene-id 42 --blend-xy \
  --tracks runs/42/smoothed.parquet --candidate-tracks runs/42/link/trajectory3d.parquet \
  --reference models/timing-numeric --alternative models/timing-numeric \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --repeats 6 --alternative-tree-device native \
  --output runs/42/trajectory-cpu.json
```

| Recording 260740, four CPU threads | Portable CPU | Native CPU | Number of proposals |
| --- | ---: | ---: | ---: |
| Triplets, including file operations | 1.796 s | 0.882 s | 5,494 |
| Triplets, computation only | 1.425 s | 0.519 s | 5,494 |
| Trajectory model, including file operations | 8.102 s | 3.925 s | 30,232 |
| Trajectory model, computation only | 6.993 s | 2.822 s | 30,232 |

We used 6,000 frames with 1,222,686 linked observations and models trained on the other four development recordings. Each cell gives the median of six passes after one warm-up. We alternated the order on four pinned Core i7-14700K cores. The file timings include loading weights, reading tracks and writing a complete review directory. They exclude interpreter startup, hologram processing, linking, smoothing and cleanup. The two CPU paths produced identical prediction CSVs for each model. See the [input hashes, predictions and individual timings](v6-cpu-comparison.json).

#### Compare two native tree implementations

The new layout reduced the time spent scoring the first two trajectory classifiers from 903 to 413 ms. The nine triplet tree calls together took 69 ms on the original tracks, down from 159 ms. The table includes the rest of each detector, so the overall reductions are smaller.

| Loaded v6 model on recording 260740 | Earlier native CPU | Compact nodes, 16 rows at a time | Faster pairs |
| --- | ---: | ---: | ---: |
| Trajectory model, with XY projection | 3.555 s | 2.975 s | 7 / 8 |
| Triplets with velocity correction | 0.616 s | 0.532 s | 12 / 12 |
| Same triplets, [five perturbations together](triplet-robustness.md#check-sensitivity-on-saved-folds) | 1.173 s | 0.978 s | 12 / 12 |

These medians compare the same exported models trained without this recording. We alternated two resident processes on four pinned Core i7-14700K cores after one warm-up each. Other jobs shared the computer. We kept all measurements, including one slower trajectory run that spent about two seconds generating candidates. The timers exclude model loading, file I/O, smoothing, reconstruction and linking. The perturbed input used seed 622913.

We checked all 14 trajectory files (370,938 rows) and 78 triplet files (680,017 rows) against their earlier versions byte for byte. Counts include repeated recordings with different rankings, models or measurement errors. The paper model also returned its expected ordered event digest from 253,120 published feature rows. The [benchmark record](compact-tree-timing.json) includes source revisions, individual runs, isolated tree timings and checksums.

#### Group repeated observations before fitting motion

Many parent pairs can lead to the same child at the same frame. RA3D now groups those proposals by frame and integer track ID before copying the 115 input measurements. Every competing score down to 0.001 still contributes to the [motion features](triplet-motion.md#what-the-second-classifier-checks) of an eligible child. The most expensive fits run once per eligible child observation.

After rescoring, a higher-ranked contact can suppress nearby duplicates only if it survives itself. The new implementation processes candidates with no higher-ranked neighbor together, removes their neighbors and repeats. It finishes long chains in rank order. If several survivors suppress a proposal, [identity suggestions](identity-review.md#find-a-later-observation-of-the-child) still assign it to the first survivor in the original ranking.

| Loaded triplets v6, 6,000 frames | Initial triplets | Eligible children | Before | After | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recording 260740 | 207,588 | 10,770 | 0.492 s | 0.464 s | 12 / 12 |
| Same recording, all five measurement changes | 389,831 | 31,788 | 0.973 s | 0.891 s | 12 / 12 |
| [Recording 260751](particle-density.md), 300 particles per frame | 175,602 | 2,782 | 0.461 s | 0.453 s | 9 / 12 |

These are medians of 12 alternating pairs after a warm-up per method, using four pinned Intel Core i7-14700K cores with other work on the host. Both methods used the same native library, numeric model, velocity correction and identity suggestions. We excluded the scored recording from model fitting. The [measurement changes](triplet-robustness.md#check-sensitivity-on-saved-folds) used seed 622913. Times include proposal generation through identity suggestions, excluding loading, I/O and upstream tracking.

On these three inputs, all 277 motion variables, the child rows and the fitted positions were identical. Across 80 saved v5, v6 and fitted-model outputs, all 683,874 prediction rows matched, including 35 files with identity suggestions enabled. These checks count repeated recordings under different measurement and model settings. See the [individual timings and checksums](triplet-grouping.json).

#### Build triplet features and find parent pairs

The detector fills a single array of 115 features in blocks of at most 30,000 triplets. The workers reuse the parent and child coordinates and write to disjoint parts of the array. Each feature occupies contiguous memory for the tree traversal. The native frame and depth grid now skips self matches and returns each parent pair only once. When just one member shows a size change, gap or track ending, that observation triggers the search regardless of its row number.

| Raw linked input, 6,000 frames | Before | After | Time saved |
| --- | ---: | ---: | ---: |
| 260740, original measurements | 0.467 s | 0.410 s | 12.3% |
| 260740, [all five measurement changes](triplet-robustness.md#check-sensitivity-on-saved-folds) | 0.876 s | 0.767 s | 12.5% |
| 260751, 300 particles per frame | 0.453 s | 0.383 s | 15.4% |
| 260740, all changes and [proposal rescoring](triplet-rescorer.md) | 0.856 s | 0.745 s | 13.0% |

These are medians for complete predictions with loaded tracks and numeric v6 models. Each row used four pinned Intel Core i7-14700K cores, one warm-up per build and 12 paired runs in alternating order with other work on the host. The new build ran faster in all 48 pairs. Both builds used native inference and velocity correction. The last two rows also used identity suggestions. Times exclude HoloD3, linking, model loading and file operations. Compare within each row because the options and workloads differ.

On recording 260740, peak resident memory through the first native prediction fell from 1.30 to 1.17 GiB on original inputs and from 1.60 to 1.39 GiB with all changes. Each measurement used a separate process and includes the interpreter and imported libraries. These are single observations.

All 115 inputs were bitwise identical for 9,470,916 triplets from 39 recording and measurement combinations. All columns matched for 587,180 prediction rows in 78 tables, with and without rescoring. A [separate check of the portable path](triplet-packing.json) compared 597,419 triplets on two of those inputs. The record includes the individual times, memory measurements, source hashes and prediction digests.

#### Accelerate the motion and contact models

Use an [exported triplet model](triplet-offsets.md#export-a-small-inference-model) and `--tree-device native` to accelerate the 277-input motion verifier, contact time and position models and optional identity classifier. Rebuild the extension after upgrading. Earlier builds support up to 128 features and use scikit-learn for the larger models. The current CPU extension handles up to 1,024 features and uses smaller blocks of rows for these later stages. The four offset regressors and the exact-frame classifier can now [process the same rows together](review-speed.md#native-timing-with-the-latest-triplet-detector), even for a short list. Individual numeric forests with fewer than 1,024 rows still use scikit-learn. Fitted models in the original format also use scikit-learn for these stages.

| Loaded numeric model and input | Only first classifier accelerated | All eligible trees accelerated |
| --- | ---: | ---: |
| v4, original tracks | 0.668 s | 0.635 s |
| v4, all five measurement changes | 1.434 s | 1.328 s |
| v5, original tracks | 0.657 s | 0.610 s |
| v5, all five measurement changes | 1.451 s | 1.295 s |

Each row compares two ways to run the same model on 6,000 frames of recording 260740, which the fits excluded. These are medians of 12 alternating pairs after one warm-up on four pinned Intel Core i7-14700K cores. Other jobs shared the machine. Compare columns within each row. Both modes used native search and parallel features. Times cover `TripletDetector.predict` with tracks and models in memory. The [five changes](triplet-robustness.md#which-measurement-errors-mattered) used seed 622913.

Every timed prediction matched the saved output exactly. We also checked the exported v5 model on [nine input conditions](identity-review.md#how-sensitive-is-the-result-to-the-tracks) across five development recordings. All 45 prediction files with 433,952 proposals matched byte for byte, including identity scores. The [benchmark record](triplet-native-trees.json) includes individual times, accelerated stages and prediction hashes.

To compare both CPU modes on your recording, supply the same model twice. This script checks that all CSV digests match before reporting timing ratios.

```bash
python examples/benchmark_tracks.py --triplets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet \
  --reference models/triplets-augmented --alternative models/triplets-augmented \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --repeats 8 --alternative-tree-device native \
  --output runs/42/cpu-timing.json
```

#### Run the trajectory model in parallel

With `ra3d infer-tracks --tree-device native --cpu-threads 4`, RA3D processes independent groups of 16,384 static candidates and 4,096 motion or timing proposals on up to four threads. Each worker reads the complete recording. The results return in the original order before the next scoring stage. Competition between proposals and the final ranking still use the full scene.

The [numeric trajectory export](trajectory-only.md#export-a-trajectory-model) also makes the correction and ranking trees eligible for native scoring. For a v6 detector, check `audit.tree_acceleration` for three classifiers and eight regressors when every stage has at least 1,024 rows. Training and portable inference keep the original serial feature preparation.

We timed 6,000 frames of recording 260740 with raw and smoothed tracks already in memory. There were 1,222,686 linked observations, 679,700 initial candidates and 30,232 final proposals. The model was trained on the other four recordings. Each timed run loaded fresh weights, projected the coordinates and checked every prediction against the fitted model's output.

| Model and feature preparation | Model loading plus prediction | Prediction alone |
| --- | ---: | ---: |
| Fitted model, serial blocks | 6.688 s | 6.058 s |
| Numeric export, serial blocks | 5.918 s | 5.907 s |
| Numeric export, parallel blocks | 4.819 s | 4.808 s |

All three rows used the native tree implementation on four pinned Intel Core i7-14700K cores. The first two rows isolate the earlier serial behavior. The third row used parallel blocks before the screening changes below. After one warm-up per configuration we ran all six possible orders and took medians. Other jobs shared the machine. Timing excludes file I/O for tracks and predictions, the comparison itself, reconstruction, tracking and smoothing. A separate comparison of 12 alternating pairs measured median model loading times of 625 ms and 11 ms.

Across five development recordings, fitted and exported models produced identical values in 151,239 trajectory proposals. All five exported prediction files also matched byte for byte between serial and parallel preparation. On 260740 the numeric export produced the same file with portable CPU scoring and with the first two classifiers on an RTX 4080 SUPER. See the [individual times and per-recording hashes](trajectory-export.json).

#### Reuse features for time and position corrections

The v6 trajectory detector makes two corrections to each proposal. First it predicts changes in frame, X, Y and Z from 77 features. It then fits local motion and uses 389 features to refine the same four coordinates. All four regressors in a stage now read a single numeric matrix. For eligible exports on the native CPU backend, they also share a pool of workers. Each output keeps its own trees, summation order and audit entry. The native path retains the 1,024-row minimum for these regressors.

| Recording | Tree device | Proposals | Both correction stages (ms) | Time saved in corrections | Entire trajectory prediction (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 260740 | native | 30,266 | 145.6 → 107.1 | 26.4% | 2.236 → 2.192 |
| 260740 | cpu | 30,266 | 328.5 → 312.6 | 4.8% | 4.241 → 4.207 |
| 260748 | native | 17,107 | 96.7 → 63.0 | 34.9% | 1.329 → 1.313 |
| 260748 | cpu | 17,107 | 191.5 → 178.8 | 6.6% | 2.363 → 2.331 |

We compared `5dc60c2` and `ddcdf4f` on the same four pinned Intel Core i7-14700K cores. Each revision ran in its own persistent process with a five-recording numeric v6 model, training ranks and XY projection. These synthetic recordings measure runtime in development. Both processes loaded the same linked and smoothed tracks before the timer started.

The combined time of the two correction stages fell in all 24 measured pairs. Median time for the **entire prediction** fell by 0.8–2.0%. We summed both stage times within each call and took the median of six alternating pairs after one warm-up pair. The last column times the complete `TrackDetector.predict` call. It includes candidate generation, feature extraction, selection, both corrections, projection and ranking. File access, smoothing, triplet inference and fusion are separate. For the whole combined command, see the [memory and elapsed time comparison](track-runtime.md#memory-while-preparing-candidates).

All 56 output tables, including warm-ups, matched the corresponding native reference in every column and in row order. The [timing record](trajectory-corrections.json) includes individual stage times, input digests and the model identifiers.

#### Prepare fewer columns during trajectory inference

The trajectory detector now carries 31 of the 46 initial columns into screening. It keeps every candidate, omits diagnostics such as the text label for vertical motion and converts the numeric model inputs in a single pass. For position searches, RA3D transforms coordinates in blocks of up to 256 candidate frame times and keeps the same neighbor search within each frame.

We compared the two versions with **the model and both tables already in memory**. The input, four pinned cores, native CPU trees and predicted positions were the same as in the parallel comparison above. Two Python processes alternated which version ran first. After one warm-up per version, the median of six paired runs fell from **4.592 s to 4.044 s**. Candidate generation fell from 1.111 s to 0.893 s. Preparing the inputs for the first two classifiers fell from 270 ms to 69 ms. The timings exclude model loading and output checks.

All 12 prediction files matched byte for byte across five development recordings and the negative control, with both recording ranks and [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare). On the published 260740 tracks the complete 761,775-row candidate file and a 190,444-row sample of static features also matched. See the [timings, checksums and row counts](trajectory-screening.json).

#### Fit short tracks around contact

The native path fits each axis using the observed frames in a window of up to 32 frames. It estimates an initial velocity from the two half-window medians, then downweights large residuals separately in each axis and estimates a weighted slope and intercept. Gaps keep their true durations. With one observation the diameter remains available, while the position and velocity estimate is missing. The [C++ implementation](../src/ra3d/_native.cpp) keeps the short windows in fixed-size local arrays. The [NumPy implementation](../src/ra3d/extended_motion.py) handles older builds and unsupported window sizes.

We compared all prediction columns before and after this change using the same omitted-recording models. On the five calibrated development recordings, the 26,541 v5 triplet and 151,239 v6 trajectory proposals matched exactly. On recording 260740, we also checked the published tracks and a separate run with all five measurement perturbations. The additional 32,559 triplet and 105,665 trajectory rows matched exactly, including the corrected contact times and positions. This check measures numerical agreement. Detector accuracy still depends on the [input measurements](triplet-robustness.md).

We timed the same loaded models and input tables for recording 260740 on four pinned CPU cores. Both versions used native tree scoring and identical candidate searches. We changed only the line fitter, excluded one warm-up per version and alternated which version ran first. All 20 pairs favored the native fits. The [timing record](motion-lines.json) includes individual calls, observation counts and prediction hashes.

| Loaded detector | NumPy fits, median | Native fits, median | Time saved | Pairs |
| --- | ---: | ---: | ---: | ---: |
| Triplets v5 | 0.630 s | 0.593 s | 5.8% | 12 |
| Trajectory v6 | 4.065 s | 3.956 s | 2.7% | 8 |

These times include candidate generation, scoring and position updates. They exclude image processing, linking, smoothing, model loading and file I/O. The two versions ran in the same process. Compare times within this table because processor load can vary between experiments.

#### Select rows before copying trajectory features

Trajectory inference needs to know which candidates pass the [first screen](trajectory-only.md), but it never uses each rejected candidate's rank. RA3D now finds the score at the boundary of the top 40% outside the geometric gate. When the boundary splits a tied group, it takes the earliest frames first, breaking remaining ties by vanished and surviving track IDs. It preserves input order. The optional second screen sees only the three identifying columns and the score. RA3D copies all 31 columns once, for the final selection. The paper and training pipelines still compute full ranks.

On recording 260740 the first screen retained 479,626 of 679,700 candidates. The second retained 218,258 for static feature calculation. The **entire v6 prediction** on the loaded tables fell from a median of **3.829 s to 3.699 s** (3.4% less time). All eight pairs were faster on four pinned Core i7-14700K cores with native CPU scoring. Each version ran in its own process. We excluded one warm-up each and alternated the order. Times exclude model loading, I/O, tracking and smoothing.

Across five omitted development recordings and two controls, we checked all 185,469 output rows under both recording and training ranks. Predictions matched exactly by column. We also checked both settings on 260740 with the first two classifiers on an RTX 4080 SUPER. See the [paired timings and recording counts](trajectory-selection.json).

#### Find nearby survivors on the CPU

With `ra3d infer-tracks --tree-device native`, the initial search can scan each short list of particles in compiled code. It extrapolates a disappearing track to 25 frames, from 12 before its last observation through 12 after it. It tests the ellipsoidal gate only against observations at the requested frame. A candidate on the boundary is included. The scan follows the original SciPy tree order because equal scores can otherwise change which observation is retained.

| Time on 6,000 frames | Earlier search | Compiled scan | Time saved |
| --- | ---: | ---: | ---: |
| Find nearby survivors | 0.429 s | 0.242 s | 43.7% |
| Prepare all candidates for screening | 0.885 s | 0.686 s | 22.5% |
| Complete v6 trajectory prediction | 3.703 s | 3.479 s | 6.0% |

Each row includes the work above it. We used the same 1,222,686 observations from recording 260740, four pinned Intel Core i7-14700K cores, and two resident processes with the numeric model trained on the other four recordings. After a warm-up for each process we alternated the order for eight pairs. The compiled scan reduced total time in every pair. The medians exclude measurement, linking, smoothing, loading and file operations. Median peak process memory rose by 0.7%.

We checked the order of 41,324,407 pairs on 32 input tables, including published tracks and perturbed copies of development tracks. Across five development recordings and two controls, all 14 prediction files matched the earlier files byte for byte under both ranking methods. The [timings and comparison record](trajectory-frame-search.json) include the input hashes, per-recording counts and peak memory.

Rebuild the [optional extension](#speed-up-inference-on-a-cpu) to use this scan. RA3D keeps the SciPy implementation for fewer than 8,192 queries, more than 1,024 particles in any frame, very sparse or long time ranges, and older extension builds. Training and the paper workflow keep the portable search.

#### Select candidate times on the CPU

A pair of trajectories can trigger several proposals as the particles approach. With the usual ten-frame gap, proposals at frames 20, 28 and 36 form a single group because each successive gap is only eight frames. A proposal at frame 47 starts a new group. The highest static score represents each group. Equal scores favor the earlier frame, then the earlier input row.

RA3D orders the representatives by these same rules and keeps up to five for each disappearing track. It then removes candidates near an already accepted position. A suppressed candidate uses one of those five slots but cannot itself suppress another candidate. RA3D uses the rank **before** suppression to apply the [lineage penalty](algorithm.md). These choices can change which alternatives reach the final classifier.

The native CPU implementation sorts row indices and keeps a list of accepted positions for each frame. Use `ra3d infer-tracks --tree-device native` after rebuilding the [CPU extension](#speed-up-inference-on-a-cpu). The original pandas code handles very sparse frame ranges, distances close enough to a cutoff for rounding to matter, older builds, and the paper and training workflows.

| Median time on recording 260740 | Earlier selection | Native selection | Time saved |
| --- | ---: | ---: | ---: |
| Group, rank and suppress candidates | 202 ms | 27 ms | 86.7% |
| Prepare event proposals, including selection and residual correction | 399 ms | 224 ms | 43.9% |
| Complete v6 trajectory prediction | 3.575 s | 3.391 s | 5.1% |

Each row includes the work above it. Both versions used the compiled survivor search, the same numeric model trained without recording 260740 and the same 1,222,686 linked observations over 6,000 frames. We alternated two resident processes on four pinned Core i7-14700K cores for eight pairs after one warm-up each. Selection took less time in all eight pairs and the whole prediction in seven. The times exclude measurement, linking, smoothing, model loading and file I/O. Compare the two columns within this table. The earlier search benchmark ran separately.

Across five development recordings the two implementations chose the same 151,239 proposals from 1,086,692 candidates, including all source indices, ranks and scores. With two additional controls and both ranking options, all 14 prediction files were identical byte for byte. See the [individual times, recording counts and checksums](trajectory-temporal-selection.json).

#### Search for a parent after contact

If a particle reappears under a new ID after an apparent merger, the detector may have seen a tracking interruption. The [trajectory model](trajectory-only.md#check-for-continued-parent-motion) checks four later frames along each parent's extrapolated path. For each frame, the native CPU code keeps one list of measured particles and one list of positions to check. The search skips the two original tracks. RA3D falls back to SciPy for sparse or very long frame ranges, older extensions, or a queried frame containing more than 1,024 observations.

| Loaded v6 model on recording 260740 | SciPy continuation search | Native continuation search |
| --- | ---: | ---: |
| Compute the 18 continuation features | 216 ms | 79 ms |
| Compute all extended event features | 680 ms | 553 ms |
| Complete trajectory prediction | 2.767 s | 2.667 s |

Each row includes the work above it. Both runs used the same native tree, motion fit and proposal implementations. We alternated two resident processes for 12 pairs after one warm-up each, using four pinned Core i7-14700K cores and a numeric model fitted without the timed recording. The native search reduced prediction time in all 12 pairs. Medians exclude model and file loading, measurement, linking and smoothing.

Across five development scenes and two controls, we checked 2,967,504 parent positions with both ranking settings. All 18 feature columns, including missing distances, equaled their previous values. All 14 prediction files matched byte for byte. See the [individual times and checksums](continuation-timing.json).

### Score tree ensembles on a GPU

The current kernels compare measured values directly with each tree's fitted thresholds. We compared CPU and GPU scoring on development recording 260740 with four CPU threads on an Intel Core i7-14700K and a GeForce RTX 4060 Ti.

| Scope | Median on CPU | Median with GPU trees | Output checked |
| --- | ---: | ---: | --- |
| Paper model, scoring an existing 253,120-row table | 3.28 s | 2.25 s | Same ordered event digest |
| Contact timing model, from tracks to review files | 9.62 s | 8.33 s | Same CSV, 30,266 rows |
| [Verified triplets](triplet-motion.md#score-triplets-on-a-gpu), from raw tracks to review files | 2.07 s | 1.89 s | Same CSV, 5,303 rows |

The [measurement record](cuda-tree-timing.json) includes warm-ups and individual passes. The first row times four passes per device without model loading or I/O. The last two rows alternate the device order over four and eight pairs, respectively, including model loading and file I/O. All medians exclude one warm-up. The first row uses published features and the other rows use calibrated HoloD3 tracks. These measurements compare devices for each model. They do not measure the time to generate holograms or track particles.

The earlier [paired timing comparison](phase-training.md#processing-time-for-the-contact-timing-detector) used a precomputed bin table and a different GPU. It also measures a shorter CPU model. See [the accuracy trade-off](phase-training.md#what-changes-with-fewer-trees) before shortening the screens.

To speed up large candidate tables on an NVIDIA GPU, add `--tree-device cuda:0` to `infer-triplets`, `infer-tracks`, `infer-combined`, `infer` or `predict`. CPU scoring remains the default. The tree setting is independent of `--device`, which controls image reconstruction and attention where applicable. For example, the following commands score the same published features with attention on the CPU in both runs.

```bash
ra3d predict --features data/features/train/seed260740/paper92.parquet \
  --model data/models/paper --scene-id 260740 --cpu-threads 4 \
  --output runs/trees-cpu.parquet
ra3d predict --features data/features/train/seed260740/paper92.parquet \
  --model data/models/paper --scene-id 260740 --cpu-threads 4 \
  --tree-device cuda:0 --output runs/trees-gpu.parquet
```

This option requires a CUDA-enabled PyTorch installation and a compatible Triton runtime. We tested Linux with PyTorch 2.13.0+cu130, Triton 3.7.1 and an RTX 4080 SUPER. Verify the environment with `python -c "import torch, triton; print(torch.cuda.is_available(), triton.__version__)"`. An explicit request fails if the selected device or runtime is unavailable. Use `--tree-device cpu` on machines without this stack. The first GPU call can include kernel compilation.

**Which stages run on the GPU?** The [triplet detector](triplet-motion.md) can run its first classifier (115 inputs) on the GPU. Motion verification (277 inputs) stays on the CPU. For trajectory inference, the 24-input screen and 77-input static classifier are eligible. The image route also supports the three 92-input classifiers. Coordinate regression and final trajectory ranking run on the CPU. Check `audit.tree_acceleration.classifiers` in `run.json` or `tree_acceleration.classifiers` in the prediction audit. Each entry records rows, feature count and tree count for one accelerated call. Small inputs such as the demo can have an empty list.

The fast path first checks that a fitted binary classifier uses numeric splits that agree with its bin mapper. It scores at least 1,024 rows and 100 trees per call. The GPU implementation handles up to 128 input features, 1,024 trees and 64 nodes per tree. Incompatible models use the CPU. The GPU now reads the original numeric inputs directly, avoiding a separate CPU binning pass. It compares each value with the fitted double-precision threshold and follows the learned branch for missing values. A second kernel adds the double-precision leaf values in training order. At most 131,072 rows of leaf indices are kept on the GPU per batch.

To check numerical agreement, repeat the [scoring benchmark](#scoring-an-existing-feature-table) with `--tree-device cuda:0 --expect-sha256 DIGEST`, replacing `DIGEST` with the CPU result's `event_sha256`. For a full trajectory run, [benchmark the same model twice](phase-training.md#time-both-models-on-identical-inputs) with the same reference and alternative directories and add `--alternative-tree-device cuda:0`. The script checks the prediction CSV hashes across devices and reports warm-up times separately from paired timings.

### From tracks to candidate features

In a separate run on the complete development sequence 260740, giving both versions the same 1,222,682 **smoothed** observations produced 777,309 candidates with the same keys and ordering. Candidate generation took 175.51 s in the original Python loop and 1.82 s with batched frame queries and shared survivor statistics. These are single wall-clock measurements with input already loaded. They do not include image processing. Compare numerical columns with relative tolerance 1e−9 and absolute tolerance 1e−8.

The paper instead used **raw** linked observations for this search. With that input the updated code reproduced all 761,775 published wide candidate keys in order. On the published static shortlist, the 77 numerical inputs for 550,032 candidates matched the stored values at the same tolerances. The [two-table workflow](custom-data.md#choose-which-tracks-define-a-candidate) makes this distinction explicit. The model still sees individual frame gaps. A pre-event window with no simultaneous observations has count zero and missing kinematic summaries.

### Reconstructing collision images on the CPU

The image stage can reuse one complex spectrum at multiple depths. In the paired-camera demo, one CPU thread processed an image pair at four depths in a median **0.773 s**, compared with **1.842 s** for v0.1.1. This 2.38× speedup measures optical reconstruction only. The updated constructor takes an extra 0.102 s once per acquisition.

| Timed operation | Published | Updated |
| --- | ---: | ---: |
| Initialize the reconstructor once | 0.104 s | 0.206 s |
| Read both frames and compute the padded spectrum | 0.995 s | 0.533 s |
| Propagate to one requested depth with a cached spectrum | 0.215 s | 0.062 s |
| One pair and four depths | 1.842 s | 0.773 s |

The implementation skips identity calibration, precomputes the two phase-retrieval transfers, and evaluates propagation once per distinct float32 frequency value. An index restores the full Fourier grid. Depth is continuous. This optimization never rounds a requested slice or reuses a neighboring slice. On a CPU, a unit complex number can be computed directly from the phase. CUDA retains its complex exponential.

Frame 5253 warms the FFT library. The other three pairs supply the wall times. Depth time is the median over 12 calls, and total time is the median of three sums. At the tested precision the two runs had identical complex spectra, all 16 intensity arrays and all means used for boundary padding, including the warm-up. The digest is specific to the hardware and numerical libraries. A separate small CUDA test checks values against a dense grid on the same device.

```bash
ra3d download --tier demo --output data --extract
python examples/benchmark_reconstruction.py --acquisition data/demo/acquisition.yaml \
  --frames 5253 5254 5261 5262 --depths 1 127.125 381.07 899.875 --cpu-threads 1
```

### Measure the cost of collision crops

Feature extraction normally needs a 128 × 128 patch around each particle pair. When every requested patch at a given frame and depth lies inside the sensor, the reconstructor computes intensity only on those patches. On CUDA it copies the resulting patches to the CPU together. It still propagates the entire complex field at the requested fractional depth. Several candidates at the same rounded center share one crop and one connected-component calculation.

When any patch extends beyond the sensor, RA3D computes the full intensity plane and uses its mean for padding. It also falls back to the full plane when the requested patches together cover at least as many pixels as the plane. This keeps the boundary calculation and its floating-point reduction order unchanged.

To measure this part of the pipeline, use a saved `ra3d infer` directory with `image_features.parquet` and `tracks.parquet`. A run made with an external image bank may lack the first file. Choose a candidate frame range represented in the table. For the [35-frame example](getting-started.md), use the following command.

```bash
python examples/benchmark_image_crops.py --run runs/first \
  --acquisition data/demo/acquisition.yaml --first-frame 5258 --frames 16 \
  --device cpu --cpu-threads 2 --repeats 2 --check-saved --output runs/crop-times.json
```

The [benchmark](../examples/benchmark_image_crops.py) runs each method once to warm up, alternates their order, and checks the original keys and all 15 image features exactly on every pass. `--check-saved` also compares them to the input file. Use this option when rerunning on the same hardware with the original optics, tracks and images.

Wall time includes image reads, phase retrieval, propagation, cropping and feature extraction for the selected candidates. It excludes model scoring, loading the tables, initializing the reconstructor, checkpoints and output. `returned_float32_pixels` counts intensity values passed to the CPU processing step. It does not count Fourier coefficients or measure total memory traffic. Compare both time and plane counts because the benefit depends on the number of depths, repeated centers and boundary requests.

#### Measured image feature time

On two 64-frame intervals in synthetic scene 260740, the faster path returned the same 15 image features as both dense propagation and the saved run for all **2,498 proposals**. The savings depended on the fraction of planes where the crops fit inside the sensor.

| Input and candidate frames | Proposals | Cropped / requested planes | Dense median | Crop median | Wall time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 35-frame CPU example, 5258–5273 | 33 | 18 / 51 | 6.50 s | 6.01 s | 7.5% |
| GPU, 1200–1263 | 298 | 473 / 586 | 2.78 s | 2.39 s | 14.1% |
| GPU, 3000–3063 | 2,200 | 1,051 / 3,844 | 9.07 s | 8.23 s | 9.3% |

The CPU example used two threads on an Intel Core i7-14700K with two timed passes per method. The GPU comparison used an RTX 4080 SUPER, four CPU threads and four timed passes per method. Both ran alongside other workloads. To measure your recording, use the same command with your own run and acquisition, `--first-frame 1200 --frames 64 --cpu-threads 4 --device cuda:0 --repeats 4`. Repeat with `--first-frame 3000` and a fresh output. The [measurement record](image-crop-timing.json) includes all passes, fallback counts and input hashes. This comparison covers two short intervals. It does not estimate the full recording's processing time.

#### Overlap image reads and segmentation with CUDA

When you reconstruct holograms with `--device cuda:0`, RA3D now reads one frame ahead and [measures crops while the GPU computes the next depth](algorithm.md#what-the-image-features-measure). Two additional CPU workers share the work. Try `--no-image-prefetch` when CPU capacity or memory is limited. CPU reconstruction keeps serial execution by default. To test overlap on the CPU, pass `--image-prefetch`. These options apply to `infer`, `features --kind image` and `prepare-training`. A saved image bank bypasses reconstruction. Direct calls to `frame_fft()` and `intensity()` still read on demand.

Use `--compare-prefetch` with the crop benchmark to keep cropping enabled on both passes. Without this flag, the benchmark keeps prefetch off and compares full planes with crops. Replace the paths and frame ranges with ones from your own saved run.

```bash
for start in 1200 3000
do
  python examples/benchmark_image_crops.py --run runs/260740/collision \
    --acquisition runs/260740/acquisition.yaml --first-frame "$start" --frames 64 \
    --device cuda:0 --cpu-threads 4 --repeats 4 --compare-prefetch --check-saved \
    --output "runs/260740/prefetch-$start.json"
done
```

| Candidate frames in 260740 | Proposals | Frame requests measured / skipped | Serial median | Prefetch median | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1200–1263 | 298 | 2,682 / 0 | 2.412 s | 1.448 s | 1.67× |
| 3000–3063 | 2,200 | 19,704 / 96 | 7.826 s | 4.287 s | 1.83× |

Each proposal requests nine earlier frames. Multiple proposals can use the same frame. All keys and 15 image features matched the saved values exactly on every pass. Each median uses four timed passes in alternating order after one warm-up per method. The machine had an RTX 4080 SUPER and an Intel Core i7-14700K. Both methods were restricted to the same four logical CPUs. These times cover image feature extraction only, with the same exclusions as the crop benchmark. The [measurement record](image-prefetch-timing.json) includes every timed pass and the input hashes.

On the complete **6,000-frame recording**, a call to `workflow.infer` took **449.18 s** in serial mode and **246.68 s** with prefetch. Of the 6,000 frame pairs, 5,986 were needed for the 119,907 image candidates. Both calls reproduced the checksums of all six saved tables, including 26,935 final predictions. The image checkpoint counts, areas, last frame and input fingerprint also matched exactly.

These were separate processes on a shared machine, one run per setting with prefetch first and CUDA initialized before timing. Each call read linked tracks, smoothed tracks and holograms, ran the released paper detector and the [motion reranker](#what-the-motion-model-changes), and wrote checkpoints and results. The measurements exclude HoloD3 detection, linking and smoothing. The model had seen this recording during training. This check tests processing time and numerical agreement.

Use fresh output directories and omit `--image-bank` to measure both paths from the same files. The CLI also includes Python startup and device initialization in the time you observe.

```bash
for mode in image-prefetch no-image-prefetch
do
  ra3d infer --scene-id 260740 --model data/models/paper --reranker models/motion \
    --tracks runs/260740/smooth.parquet --candidate-tracks runs/260740/link/trajectory3d.parquet \
    --acquisition runs/260740/acquisition.yaml --device cuda:0 --cpu-threads 4 \
    "--$mode" --output "runs/260740/$mode"
done
```

## Time to score a ranked list

When predictions and annotations are already in memory, the [event evaluator](algorithm.md#how-one-matching-pass-gives-the-entire-curve) can check every distinct score cutoff in a single matching pass. The table compares wall times for **the entire precision–recall curve**, including AP and both precision targets. The five synthetic development recordings contain 10,000 labeled mergers. [Model settings and review limits](choose-detector.md) describe the three proposal queues.

| Input | Proposals | Projected XY, earlier → current | Strict 3D, earlier → current |
| --- | ---: | ---: | ---: |
| Ranked triplets v6 | 26,565 | 328.4 → 20.1 ms | 290.7 → 15.8 ms |
| Usual combination | 151,591 | 835.8 → 63.9 ms | 610.2 → 29.9 ms |
| Keep both positions | 177,804 | 1,028.8 → 79.3 ms | 756.3 → 44.0 ms |

These are median times on an Intel Core i7-14700K with four logical CPUs available. Each comparison used one warmup and six alternating pairs. The [individual measurements](event-matching-timing.json) include two more development controls. We compared both protocols on 57 input sets. All 114 curves agreed exactly, including thresholds, counts, precision, recall, F1 and AP. The [per-event comparison](choose-detector.md#which-mergers-did-the-new-model-find) also needs the identities of the matched annotations. The old and new matching paths produced the same flags on 81 recording and detector combinations.

For training, assigning first-stage triplet labels on recording 260740 took 55.3 ms for 207,588 triplets, down from 331.9 ms. Constructing motion targets from 10,770 children with the original measurements took 35.1 ms, down from 166.9 ms. This includes checking identities and assigning delay and offset targets. Across five recordings we checked 1,017,032 first-stage rows and 1,966,896 motion rows, including perturbed and repeated training views. The labels, weights, identities and offset targets agreed exactly. These timings exclude feature extraction, classifier fitting, detector inference and file access.

### Compare several saved rankings

[compare_detectors.py](../examples/compare_detectors.py) reports a fixed cutoff and any requested review budgets under both matching rules. It now builds the eligible event pairs once per rule for all requested cutoffs, stopping at the longest selected prefix. It solves the one-to-one assignment separately for each distinct prefix length because admitting more proposals can change the partner of a previous match.

| Development recording | Settings | Prediction rows read | Earlier script | Current script | Current with `--localization` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260740, 2,000 mergers | 17 | 400,470 | 1.444 s | 0.705 s | 1.012 s |
| 260748, 100 mergers | 18 | 215,647 | 0.675 s | 0.366 s | 0.582 s |

These are median wall times **from saved predictions through writing the comparisons**, including cached file reads. Each setting had a fixed cutoff and two budgets, 1,800 and 2,000 reviews on the first recording and 90 and 100 on the second. The counts include repeated tables evaluated with different cutoffs or depth conventions. Detector inference and image reconstruction are excluded.

We used four logical CPUs on an Intel Core i7-14700K, one warmup and six timed repetitions per variant in rotating order. Other processing ran on separate CPU sets. The summary, operating points and event flags were byte-identical to the earlier script for both recordings. See `paired_comparisons` in the [timing data](event-matching-timing.json) for individual runs and source checksums.
