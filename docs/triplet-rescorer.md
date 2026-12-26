# Recheck triplets when diameter measurements vary

A change in a measured diameter affects both the estimated volume of a droplet and its apparent growth at contact. If that uncertainty matters in your recordings, try the **optional proposal rescorer** with [triplets v6](triplet-delays.md). It learns from additional examples with perturbed measurements and checks likely pairs of parents and a child before the detector fits their motion.

On five simulated recordings with 2% added diameter noise, rescoring found **9,505 instead of 9,454 distinct contacts** in the first 10,000 reviews. On unchanged measurements the gain was four. A separate, denser simulation lost one of 100 contacts at a budget of 100. We keep the option off by default. Compare both approaches on annotated recordings representative of your instrument.

## Run an existing pair of models

You need raw linked observations and two matching model directories. The original v6 weights stay in `models/contact-delayed`. The supplement contains `rescorer.json` and `weights.safetensors`. Use the same [depth calibration and units](custom-data.md) as your observations. The following example uses a [6,000-frame simulation with 100 mergers](rare-collisions.md). Only the evaluation step needs labels.

```bash
ra3d infer-triplets --model models/contact-delayed \
  --rescorer models/proposal-rescorer --blend-velocity \
  --scene-id 260748 --tracks raw.parquet --measurement-first-plane-um 74900 \
  --event-origin-um 74900 --pixel-pitch-um 10 --slice-spacing-um 100 \
  --image-size-px 1024 --fps 4000 --cpu-threads 4 --output runs/rescored

ra3d evaluate --predictions runs/rescored/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --review-budget 90 100 --threshold 0.9357673608630925 --output runs/rescored-3d
```

The example produced 807 proposals. The cutoff selected 89, all strict matches. The first 100 contained 91 strict matches. Omit `--rescorer` and use a fresh output directory to compare against the original detector. Its corresponding example cutoff is `0.9364455789988638`. These cutoffs were chosen on development recordings for 90% **projected** recall. They do not guarantee 90% recall in 3D or on your data.

In `run.json`, `audit.rescorer.rescored_triplets` counts proposals sent to the additional classifier. Several proposals can refer to the same child. The same block records both digests and the training recipe. For repeated Python calls, construct `TripletDetector("models/contact-delayed", rescorer="models/proposal-rescorer")` once. A mismatch in the v6 manifest, recipe or supplemental weights stops loading.

## Train on your measurements

Begin with a [v6 fit with saved folds](triplet-delays.md#fit-and-run) and the project used to train it. Each scene must have complete annotations and a particle identity mapping. The fitting command verifies the original input hashes and units before it generates new proposals.

```bash
ra3d train-triplet-rescorer --project runs/phase-training.yaml \
  --model models/triplets-delayed --cpu-threads 4 --save-fold-models \
  --output models/proposal-rescorer
```

For deployment alone, omit `--save-fold-models`. You can use a fitted v6 model or its matching [numeric export](triplet-delays.md#fit-and-run) for that command. The exported base model has no validation folds. To deploy the supplement, copy just the two files in its top-level directory alongside the base model in their own directory. Keep the fold directories for evaluation only.

1. Rebuild the [115 proposal features](triplets.md#how-the-model-works) for three versions of each training recording. Use a weight of 1 per original row and 0.25 per row from each modified version. One adds independent Gaussian diameter noise with a relative standard deviation of 2%. The other also drops 5% of observations, starts fragments with probability 0.02 and adds Gaussian errors of 0.2 pixels per lateral axis and one slice in depth. All changes occur after linking. Training uses seed 8903.
2. Recompute labels for each version. For each parent-to-child lag, match at most one proposal per truth event at the exact annotated frame, within 80 µm laterally and 500 µm in depth. Favor matching identities and smaller absolute volume residuals when allocating positives.
3. Fit a second histogram gradient boosting classifier with 150 iterations, at most 15 leaves per tree, at least 20 rows per leaf, learning rate 0.08 and L2 penalty 2. Keep the existing motion, position and identity models fixed.
4. At inference, compute the original score for every proposal. For scores of at least 0.001, average the two **log odds** and apply the logistic function. Lower scores stay below the evidence threshold. Apply the [usual child grouping and motion checks](triplet-motion.md#what-the-second-classifier-checks), with a minimum of 0.003 for a winning proposal. Rescoring can change which parents win, the estimated contact, the ranking and the length of the list.

The five-recording fit used 4,664,891 training rows, including 81,868 positive rows across lags and measurement versions. These are repeated views of 10,000 annotated events. The supplement took 112 seconds to fit on four pinned Intel Core i7-14700K cores, used 13.6 GiB peak resident memory and produced 57,038 bytes of weights. Including five out-of-fold fits took 350 seconds.

## Compare at a fixed review budget

These are **synthetic development results** on [calibrated HoloD3 tracks](triplet-inputs.md), with velocity correction enabled for both models. Each of five recordings was excluded from all fits used to score it. The 30,000 frames contain 10,000 prescribed events in total. We used these recordings to select the method. Strict matching assigns each prediction and each event at most once, within two frames, 100 µm in XY and 500 µm in Z. Projected matching allows five frames and 350 µm in XY and ignores Z. The ranking keeps complete score ties together.

| Input, evaluation seed 622913 | Strict AP, v6 → rescored | Strict matches in 10,000 reviews, v6 → rescored |
| --- | ---: | ---: |
| Original linked observations | 0.96817 → 0.96888 | 9,585 → 9,589 |
| 2% diameter noise | 0.95924 → 0.96404 | 9,454 → 9,505 |
| 5% missing observations | 0.95582 → 0.95752 | 9,451 → 9,460 |
| Fragmented tracks | 0.96503 → 0.96716 | 9,540 → 9,546 |
| Lateral noise | 0.96774 → 0.96801 | 9,582 → 9,579 |
| Depth noise | 0.96498 → 0.96541 | 9,545 → 9,548 |
| All five changes | 0.93541 → 0.94197 | 9,148 → 9,211 |

A different draw of the same errors (seed 7501) gave 9,462 → 9,486 for diameter, 9,468 → 9,470 for missing observations and 9,192 → 9,248 for all five. The underlying recordings are the same. Under all five changes with seed 622913, the original cutoffs gave 7,071 strict matches in 7,121 reviews versus 7,756 in 7,819. Most of that difference reflects the longer queue. At equal effort the gain was 63.

With [both position estimates retained](alternative-positions.md) and a trajectory weight of 0.2 using training ranks, the original measurements gave 9,671 → 9,667 strict matches in 10,000 reviews. Under all five changes this became 9,276 → 9,300. If you also need [verified identities](identity-review.md), check them separately. On original measurements, rescoring alone left 8,870 of the first 10,000 with a strict location match and all three identities verified. Adding `--suggest-identities` raised that to 8,953. The original v6 detector with suggestions gave 8,959.

In the [three lower-rate simulations](particle-density.md) with 100, 200 and 300 particles per frame, rescoring changed strict matches at 100 reviews from 95 → 94, 90 → 91 and 90 → 89. Neither detector selected a proposal at its own cutoff in the 6,000-frame zero-merger control. These small samples cannot establish a reliable density trend.

## Check sensitivity on your training folds

```bash
python examples/stress_triplets.py --project runs/phase-training.yaml \
  --model models/triplets-delayed --rescorer models/proposal-rescorer \
  --blend-velocity --cpu-threads 4 --seed 622913 --threshold 0.9357673608630925 \
  --review-budget 9000 10000 --output runs/rescored-stress
```

The script first checks the saved predictions of the unmodified detector. It then loads the matching supplement for each omitted recording. Read `summaries.all.metrics.review_budgets.strict_3d` in `summary.json` for the joint changes at equal review effort, and `summaries.all.selected` for the cutoff. Replace `all` with `clean` or `diameter` for the individual comparisons. Use a fresh output directory and omit `--rescorer` to run the baseline. Adjust the budgets to your dataset size. A technical [input check](custom-data.md#inspect-a-recording-before-inference) helps identify large jumps, but cannot determine the independent noise distribution.

## Processing time

The extra classifier costs time. If it rejects enough weak candidates it also saves motion fits. The following measurements include search, scoring and positioning after loading models and tracks. They exclude HoloD3, linking and file operations.

| Recording and input | Proposals rescored / generated | Children sent to motion fitting, v6 → rescored | Median seconds, v6 → rescored |
| --- | ---: | ---: | ---: |
| 260740, original | 49,638 / 207,588 | 10,770 → 10,300 | 0.609 → 0.644 |
| 260740, diameter | 163,375 / 358,692 | 38,161 → 25,993 | 1.200 → 1.126 |
| 260740, all five | 151,918 / 389,831 | 31,788 → 24,815 | 1.175 → 1.139 |
| 260751, 300 particles per frame | 16,812 / 175,602 | 2,782 → 2,414 | 0.600 → 0.586 |

Each row covers 6,000 frames using [native CPU inference](performance.md#speed-up-inference-on-a-cpu) on four pinned i7-14700K cores with other work running. We alternated order over eight paired runs after a warm-up pair. The [numerical record](triplet-rescorer.json) includes every timing, input variants, model digests, cutoffs and control results. On 260740 the fitted and exported detector gave identical prediction tables with the supplement on the portable CPU, native CPU and CUDA paths for the original and jointly perturbed measurements.
