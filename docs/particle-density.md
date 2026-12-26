# Choosing a review budget at different particle densities

**With only raw tracks, start with [triplets v6](triplet-delays.md) and check the first 100 proposals on a labeled recording.** In three simulations with 100 prescribed mergers each, this found 95, 90 and 90 strict 3D matches. A fixed score cutoff gave shorter lists, with 89, 88 and 84 matches. A high precision at the cutoff can hide lost contacts.

If smoothed tracks are also available, compare the [trajectory combination](triplets.md#combine-with-a-calibrated-run) at the same review budget. A trajectory estimate can recover events missed by the triplet search. Whether it earns a place in the first 100 depends on the ranking.

## Compare the same number of reviews

Each column gives the number of distinct contacts matched in 3D. The last three columns each use a separate 6,000-frame simulation and a budget of 100 reviews. The first numeric column pools five earlier recordings with 2,000 contacts each. We omitted each recording from all fits used to score it. The reference for trajectory ranks also came from the training recordings of that fold.

| Detector and combination rule | 10,000 reviews on five recordings | 100 particles per frame | 200 particles per frame | 300 particles per frame |
| --- | ---: | ---: | ---: | ---: |
| Trajectory v6 with training ranks | 8,204 | 86 | 75 | 88 |
| Triplets v6 with velocity correction | 9,585 | 95 | 90 | 90 |
| Combine at weight 1 | 9,658 | 95 | 91 | 94 |
| Combine at weight 0.5 | 9,672 | 95 | 91 | 93 |
| Combine at weight 0.2 | 9,681 | 95 | 91 | 90 |
| Keep both positions at weight 0.2 | 9,671 | 95 | 92 | 90 |

All combinations above use training ranks and the same velocity correction. Weight 1 leaves the trajectory score unchanged before combination. A smaller weight reduces its influence. The usual rule can replace a trajectory position with the observed triplet's estimated contact. [Keeping both positions](alternative-positions.md) preserves the two estimates and lowers the score of potential duplicates.

The 300-particle example shows why it helps to check more than one metric. At weight 1 the usual combination gained five contacts and lost one relative to triplets alone in the first 100 reviews. **Keeping both positions at weight 0.2 reached 99 of 100 contacts somewhere in the full list**, compared with 95 at weight 1 under the usual rule. It had higher strict average precision (0.95661 versus 0.94703) but four fewer matches within the first 100.

## Check a fixed cutoff separately

The v6 triplet cutoff of `0.9364455789988638` is the highest score that retained at least 9,000 projected matches across the five omitted recordings. We applied it unchanged after fitting all five. The scores have no probability calibration. A new instrument or particle population needs its own labeled validation.

| Recording | Particles per frame | All triplet proposals | Reviews at cutoff | Strict matches | Unmatched reviews | Missed events | Strict AP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 260766 | 100 | 333 | 90 | 89 | 1 | 11 | 0.97244 |
| 260748 | 200 | 968 | 88 | 88 | 0 | 12 | 0.92459 |
| 260751 | 300 | 1,928 | 84 | 84 | 0 | 16 | 0.90877 |

Trajectory v6 was particularly sensitive to how it ranked candidates. At one common cutoff (`0.6052729182329136`), ranking within each recording gave 130, 601 and 1,613 reviews. Using [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare) gave 96, 96 and 100. Strict matches changed from 87 to 86, 76 to 75 and 88 to 88. On a [separate empty control](performance.md#what-happened-with-no-prescribed-mergers) with 200 particles per frame, the same change reduced the queue from 787 to two. Triplets v6 returned zero at its cutoff on that control.

We allow one proposal per event and one event per proposal. Strict matching allows two frames, 100 µm in XY and 500 µm in Z. Projected matching allows five frames and 350 µm in XY with no depth restriction. Cutoffs include ties. A review budget stops before a tied group that would exceed the limit. AP uses the full ranking.

## What changed in the input tracks?

We matched each frame's linked observations to simulated particle centers in XY within eight pixels. The [assignment](../examples/audit_tracking.py) maximizes the number of matches before minimizing total XY distance. Depth error uses those matched observations. The final column counts pairs of observations of the same simulated particle exactly 100 frames apart that kept the same track ID. Its denominator includes only pairs with both endpoints matched. At 4,000 frames/s this spans 25 ms. Intermediate observations need not be present.

| Particles per frame | Linked observations | Matched / true observations | Mean absolute depth error | Same ID / matched endpoint pairs |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 614,788 | 593,327 / 600,000 | 52.2 µm | 348,082 / 353,938 (98.35%) |
| 200 | 1,217,482 | 1,176,361 / 1,200,000 | 99.3 µm | 696,250 / 720,170 (96.68%) |
| 300 | 1,802,263 | 1,744,623 / 1,800,000 | 127.9 µm | 992,486 / 1,046,369 (94.85%) |

The updated HoloD3 pipeline used revision `f5d48dc`, `phase-overlap-i56`, YOLO and rim-corrected depth and diameter. Linker `633c182` used split depth repair. Only the trajectory model required a second, automatically smoothed table. The reconstruction started at 74,900 µm, the same as the event depth origin.

## Try the comparison on your data

Use [raw and smoothed tables with matching observation keys](custom-data.md), a [v6 triplet export](triplet-delays.md#fit-and-run), a [trajectory export and its matching training reference](trajectory-only.md#export-a-trajectory-model), and an exhaustive event table. Change the scene ID, optical distances and units for your acquisition. The simulation defaults here are 10 µm per pixel, 100 µm per slice and 4,000 frames/s. Replace `native` with `cpu` for a portable installation.

```bash
ra3d infer-triplets --model models/contact-delayed --tracks raw.parquet \
  --scene-id 260751 --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --blend-velocity --tree-device native --cpu-threads 4 --output runs/solo
ra3d infer-tracks --model models/trajectory --rank-reference models/ranks \
  --tracks smooth.parquet --candidate-tracks raw.parquet --scene-id 260751 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --tree-device native --cpu-threads 4 --output runs/base
ra3d infer-triplets --model models/contact-delayed --tracks raw.parquet \
  --scene-id 260751 --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --base-run runs/base --base-weight 1 --blend-velocity \
  --tree-device native --cpu-threads 4 --output runs/merged
ra3d evaluate --predictions runs/solo/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --threshold 0.9364455789988638 --review-budget 90 100 --output runs/solo-3d
ra3d evaluate --predictions runs/merged/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --threshold 0.9956595588567201 --review-budget 90 100 --output runs/merged-3d
```

Read `locked` and `review_budgets` in each `metrics.json`. For the last row of the comparison, add `--keep-alternatives`, set `--base-weight 0.2`, write a fresh output and use the matching cutoff `0.9504766827136382`. When you have only raw tracks, run the first command and the evaluation for `runs/solo`.

## Limits of the experiment

These are **development** results. Each density has a different particle sample and a different set of contacts. The [simulator](simulation.md) prescribed 50 chase events and 50 events stratified by size, speed and impact parameter, with additional natural mergers disabled. We used the first complete schedule in each series. At 100 particles, four earlier draws scheduled just 60, 63, 79 and 52 mergers. We excluded them before reconstruction. Requiring complete schedules may favor certain configurations.

For example, only the 300-particle draw included contacts where the true child diameter exceeded the larger parent by less than 5 µm. Triplets matched all 30 of those contacts in 100 reviews, and 60 of the other 70. These groups differ in other respects too. The three draws cannot isolate the effect of density or of diameter gain.

The 200-particle recording had already informed development. We fixed the standalone triplet cutoff and the rule keeping both positions with training ranks before scoring the new 100- and 300-particle recordings. The latter's cutoff changed from `0.9504766827136379` in the prototype to `0.9504766827136382` in the numeric export. Both selected the same number of reviews and matches on every labeled draw. We compared the other v6 combinations after examining all three recordings.

The [numerical record](particle-density.json) includes both ranking policies, thresholds, overlap in matched contacts, tracking errors, identity checks and file hashes. Each method has its own cutoff under `methods`. The comparison at the common trajectory cutoff uses `recordings` → `training_ranks_at_recording_cutoff`. Laboratory false alarm rates require separate controls.
