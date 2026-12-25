# Train a verifier for noisy measurements

Changes in the fitted diameter can make a single particle look like a merger. Missing observations can also make both incoming tracks appear to end. The optional **augmented verifier** learns to distinguish these cases by seeing modified copies of the linked observations during training. At inference it reads one unmodified table. It needs the same columns and calibration as the [motion verifier](triplet-motion.md).

## Choose a training command

| Command options for `ra3d train-triplets` | Saved model | How it scores a recording |
| --- | --- | --- |
| No verifier option | `ra3d.triplets.v1` | Rank a pair of parents and a child using 115 inputs |
| `--verify-motion` | `ra3d.triplets.v2` | Verify promising children using 277 inputs including the surrounding trajectories |
| `--augment-measurements` | `ra3d.triplets.v3` | Use the same inputs with a verifier trained on both original and perturbed observations |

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

Use `--save-fold-models` for each training run. The script applies to both verifier versions. Use the same evaluation seed to compare models on identical perturbations.

```bash
python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-augmented --seed 7501 --threshold 0.5 \
  --cpu-threads 4 --output runs/stress-augmented
```

Inspect `summary.json` for average precision, review counts at 90% recall, matches at the specified threshold and the number of candidates per recording. Each case also has one prediction table per recording. The training seed is 8903. The script rejects that seed for evaluation. Repeating with another seed tests sensitivity to the random draws on the same recordings.

The perturbations are controlled stress cases. They do not model optical reconstruction, tracking errors that swap identities, or correlations between fitted diameter and depth. A new set of draws does not provide an independent recording. Check performance on measurements representative of your experiment before using the scores to estimate collision rates.
