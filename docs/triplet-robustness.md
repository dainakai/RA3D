# Train a verifier for noisy measurements

Changes in the fitted diameter can make a single particle look like a merger. Missing observations can also make both incoming tracks appear to end. The optional **augmented verifier** learns to distinguish these cases by seeing modified copies of the linked observations during training. At inference it reads one unmodified table. It needs the same columns and calibration as the [motion verifier](triplet-motion.md).

In the five development recordings, the largest benefit came from diameter errors. With independent 2% diameter variation, strict 3D average precision rose from **0.88162 to 0.94150**. On the original measurements it rose from 0.95126 to 0.95376. See [which measurement errors mattered](#which-measurement-errors-mattered) before choosing a model.

For an existing v6 model, [train a small supplement](triplet-rescorer.md) to recheck parent and child proposals before motion fitting. This changes the competition between proposals. Use [optional position refinement](triplet-motion.md#refine-a-child-position-without-refitting) to improve the estimated location while keeping the same selected observations.

If your recording has no labels, [inspect the changes between consecutive measurements](custom-data.md#inspect-a-recording-before-inference) before choosing a model. A 2% change between observations and independent 2% noise on each diameter describe different quantities. The stress test below adds noise to each observation separately.

## Choose a training command

| Command options for `ra3d train-triplets` | Saved model | How it scores a recording |
| --- | --- | --- |
| No verifier option | `ra3d.triplets.v1` | Rank a pair of parents and a child using 115 inputs |
| `--verify-motion` | `ra3d.triplets.v2` | Verify promising children using 277 inputs including the surrounding trajectories |
| `--augment-measurements` | `ra3d.triplets.v3` | Use the same inputs with a verifier trained on both original and perturbed observations |
| `--learn-offsets` | `ra3d.triplets.v4` | Apply [learned time and position corrections](triplet-offsets.md) after the v3 verifier selects children |
| `--score-identities` | `ra3d.triplets.v5` | Keep v4 collision scores and add [evidence for the three observed identities](triplet-offsets.md#check-the-observed-particle-identities) |
| `--verify-delays` | `ra3d.triplets.v6` | Add a second motion classifier for [children observed shortly after contact](triplet-delays.md) and keep the v5 identity classifier |

The augmented option includes motion verification. The paper weights and existing triplet models remain unchanged. Use a fresh model directory for each fit. The example below uses a [training project](phase-training.md#prepare-five-development-scenes) with at least three independent labeled recordings. For a raw-only project, place the unsmoothed observations in `tracks`. When both tables are present the triplet detector uses `candidate_tracks`.

```bash
ra3d train-triplets --project runs/phase-training.yaml \
  --augment-measurements --save-fold-models \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --cpu-threads 4 --output models/triplets-augmented

ra3d infer-triplets --model models/triplets-augmented \
  --tracks runs/42/link/trajectory3d.parquet --scene-id 42 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 \
  --cpu-threads 4 --output runs/42/augmented
```

Replace the two example depths, pixel pitch, slice spacing and frame rate with the values for each acquisition. The loader selects the verifier from `triplets.json` and checks both weight files. No inference flag or additional input table is needed. Use an independent labeled recording to choose a review threshold. Changing the training weights changes the score distribution.

## What changes during training?

The first classifier learns only from the original measurements. To train the verifier, we omit the entire recording from the first fit before scoring any of its copies. The [nested validation procedure](triplet-motion.md#refit-without-sharing-recordings-between-stages) also excludes the outer test recording from every inner fit. Only the original observations of that outer recording contribute to the validation metrics in `triplets.json`.

For each training recording, we repeat the search and feature calculation on three versions of the raw tracks.

| Training observations | Weight per ordinary row | Weight per precisely localized positive |
| --- | ---: | ---: |
| Original | 1 | 3 |
| Diameter variation alone | 0.25 | 0.75 |
| All perturbations together | 0.25 | 0.75 |

These are per-row weights. The number of candidate rows can change substantially when diameters vary. The model manifest records the counts for each version under `scenes`. Targets for the verifier use event time and position, so changing a track ID does not require a fabricated particle identity.

A positive is within two frames, 100 µm in XY and 500 µm in Z of an annotated event. The threefold weight applies to positives on the **exact frame** within 80 µm in XY and 500 µm in Z. The verifier uses 220 boosting rounds and at most 23 leaves per tree. Its learning rate, minimum leaf population, regularization, search gates and suppression distances match the original verifier. Multiple children can be positive during fitting. Evaluation uses one-to-one matching.

## Check sensitivity on saved folds

The stress test changes measurements **after linking**. It uses the stored model that excluded the recording under test. The script verifies the project and input hashes and replays each clean prediction table exactly before computing the following cases.

| Case | Change |
| --- | --- |
| `clean` | Keep all original measurements |
| `missing` | Remove each observation with probability 0.05 |
| `broken` | Start a new track fragment with probability 0.02 at each within-track observation |
| `xy` | Add independent zero-mean Gaussian errors with standard deviation 0.2 pixels per axis |
| `z` | Add a zero-mean Gaussian error with standard deviation one depth slice |
| `diameter` | Multiply each diameter by one plus a zero-mean Gaussian error with standard deviation 0.02 |
| `all` | Apply the same five draws together, splitting tracks before dropping observations |

Use `--save-fold-models` for each training run. The script applies to v2 through v6. Use the same evaluation seed to compare models on identical perturbations. Add `--review-budget 9000 10000` to compare matched events at fixed limits. For v4 through v6, add `--blend-velocity` to evaluate [velocity corrections](velocity-blend.md).

```bash
python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-augmented --seed 7501 --threshold 0.5 \
  --cpu-threads 4 --output runs/stress-augmented
```

Inspect `summary.json` for average precision, review counts at 90% recall, matches at the specified threshold and the number of candidates per recording. Each case also has one prediction table per recording. The training seed is 8903. The script rejects that seed for evaluation. Repeating with another seed tests sensitivity to the random draws on the same recordings.

The perturbations are controlled stress cases. They do not model optical reconstruction, tracking errors that swap identities, or correlations between fitted diameter and depth. A new set of draws does not provide an independent recording. Check performance on measurements representative of your experiment before using the scores to estimate collision rates.

## Which measurement errors mattered?

We compared the original motion verifier (v2) and the augmented verifier (v3) on **10,000 prescribed collisions** in five synthetic recordings. Both used [calibrated HoloD3 tracks](triplet-inputs.md). For each test recording, the other four supplied all training data. We used these five recordings to develop the method. They do not establish performance on real experiments.

Projected matching allows five frames and 350 µm in XY. Strict 3D matching allows two frames, 100 µm in XY and 500 µm in depth. Each review count is the length of the ranked list at the first 9,000 projected matches. The score cutoff can differ between columns and rows.

| Test measurements | Strict AP, v2 | Strict AP, v3 | Reviews, v2 | Reviews, v3 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.95126 | 0.95376 | 9,023 | 9,014 |
| Missing observations | 0.92714 | 0.93107 | 9,065 | 9,041 |
| Broken links | 0.94780 | 0.95085 | 9,054 | 9,028 |
| XY variation | 0.95074 | 0.95379 | 9,026 | 9,014 |
| Depth variation | 0.94695 | 0.95035 | 9,044 | 9,024 |
| Diameter variation | 0.88162 | 0.94150 | 9,481 | 9,057 |
| All perturbations | 0.82473 | 0.89992 | 10,463 | 9,258 |

The table uses a second noise draw (seed 622913) made after choosing the recipe. Under all five perturbations, v3 required **1,205 fewer reviews** to reach the same recall. Projected AP rose from 0.94001 to 0.96901 and improved on each of the five recordings. The first draw (seed 7501), used during development, gave strict AP of 0.83127 and 0.90691 under the same combined conditions. The two draws use the same underlying scenes.

A fixed cutoff answers a different question. At `score ≥ 0.5` under all perturbations in the second draw, v2 matched 6,435 events in 6,545 reviews and v3 matched 9,023 in 9,298 reviews. V3 recovered more events and left more unmatched proposals at that particular cutoff. With v3 the initial triplet count grew from 1,017,032 on the original tracks to 1,896,980 under all perturbations. Plan for more processing time if measurements fluctuate.

**What did the extra training data contribute?** Holding the larger verifier and the threefold weight on precise positives fixed, training on the original tracks alone yielded 0.95373 strict AP on the original measurements and 0.83319 under all perturbations in the first draw. Adding the noisy copies gave 0.95376 and 0.90691. We tried weights of 0.1, 0.25 and 0.5 per noisy row. We selected 0.25 with the threefold multiplier to balance strict accuracy, timing and identity agreement.

### Accuracy on the original measurements

| Detector | Projected AP | Strict AP | Best projected F1 | Reviews for 9,000 matches |
| --- | ---: | ---: | ---: | ---: |
| Original verifier (v2) | 0.98219 | 0.95126 | 0.96646 | 9,023 |
| Augmented verifier (v3) | 0.98242 | 0.95376 | 0.97059 | 9,014 |
| Calibrated trajectory model plus v2 | 0.99061 | 0.95948 | 0.97771 | 9,027 |
| Calibrated trajectory model plus v3 | 0.99226 | 0.96390 | 0.97992 | 9,019 |

At the pooled 90% recall point for each standalone model, 8,765 of the 9,000 v3 matches fell on the annotated frame, up from 8,664 for v2. Both parents and the child had the correct physical identities in 8,487 v3 matches, up from 8,449. For v3, 352 matches lacked a complete identity mapping and 161 had an identity disagreement. The development cutoffs for this [identity audit](triplets.md#which-particles-were-involved) were 0.8226923432293238 for v2 and 0.9311135199098772 for v3.

The [combined ranking](triplets.md#combine-with-a-calibrated-run) increases coverage. At the unchanged trajectory training cutoffs, replacing v2 with v3 increased projected matches from 9,773 to 9,822 and unmatched reviews from 302 to 345. The two triplet models use different training weights, so recalibrate the cutoff on separate labeled data.

With each detector trained on calibrated tracks and evaluated on [three measurements of the same holograms](triplet-inputs.md), strict AP changed as follows.

| Input at inference | Original v2 | Augmented v3 |
| --- | ---: | ---: |
| Published tracks | 0.74067 | 0.76360 |
| Updated measurements at the historical first plane | 0.90139 | 0.90275 |
| Updated measurements at the calibrated first plane | 0.95126 | 0.95376 |

Augmentation improved tolerance to changed inputs. The depth range and the measurement pipeline still had the larger effect.

### Processing cost

The v3 verifier learned from 51,867 original child observations, 181,310 with diameter perturbations and 160,609 with all perturbations. Fitting the final model and saving all five validation folds took 8 minutes 16 seconds and about 6.4 GiB peak resident memory with eight CPU threads on this machine.

For one 6,000-frame recording (260740), median time from model and raw table loading through review file output was **1.96 s for v2 and 1.99 s for v3**. A separate comparison of v3 on the CPU and with GPU tree scoring measured **1.99 s and 1.83 s**, respectively. Both devices produced identical CSV and Parquet predictions for v3 alone and in combination with the trajectory detector.

We used four threads on an Intel Core i7-14700K and a GeForce RTX 4060 Ti. Each comparison used eight alternating pairs after one warm-up per configuration. Separate training jobs ran concurrently on other cores and another GPU. These timings exclude Python startup, particle measurement, linking and evaluation.

### Reproduce the checks

1. Train both versions with `--save-fold-models`. Use the same training YAML, first plane and event origin for both. Change `--augment-measurements` to `--verify-motion` for v2.
2. Run the [stress test](#check-sensitivity-on-saved-folds) for both models with seeds 7501 and 622913. Give each run a fresh output path.
3. For combined scores, follow the [trajectory comparison](triplet-motion.md#reproduce-the-measurements) with the augmented model. If the triplet model was trained with a separate raw-only YAML, pass that file as `--triplet-project`. Keep the same training recordings and annotations. The script checks the scene IDs, hashes of measurements and annotations, and units.
4. To repeat the measurement comparison, follow the [three-input procedure](triplet-inputs.md#reproduce-the-comparison), train the augmented model on the aligned project and use `--trained-on aligned`.
5. For timings, follow the [paired device benchmark](triplet-motion.md#score-triplets-on-a-gpu). Use the two different model directories and omit `--alternative-tree-device` to compare their CPU times.

The [numerical record](triplet-robustness.json) includes model and input hashes, seven training variants, both measurement draws, per-scene projected AP, operating points, identity checks and the timing of every pass.
