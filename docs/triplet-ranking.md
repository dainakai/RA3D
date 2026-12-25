# Rank a combined review list

**If your reviewers can inspect a fixed number of events, compare how many true contacts each list contains at that limit.** On five synthetic development recordings, the first 10,000 proposals from [v4 triplets](triplet-offsets.md) contained 9,558 strict 3D matches. Adding [trajectory detections](triplets.md#combine-with-a-calibrated-run) raised this to 9,639. Giving the trajectory scores half their usual weight raised it to 9,652. With only 9,000 reviews, v4 alone matched 8,970 and the half-weight combination matched 8,967.

If changing the weight leaves a contact out of reach, [keep both estimates of the contact](alternative-positions.md). This option preserves both detectors' times and positions. It gives nearby alternatives lower priority and increases the size of the saved table. The results below use the usual combination.

## Choose a weight

Start from a complete calibrated trajectory or [image run](image-training.md#run-the-combination-on-a-new-recording) made with the same raw table. The example uses [the simulated camera geometry](event-projection.md#choose-the-physical-origin). Supply the actual distances and sampling units for your recording.

```bash
ra3d infer-triplets --model models/triplets-offsets --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --base-run runs/42/trajectory-base \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --base-weight 0.5 --cpu-threads 4 --output runs/42/weighted
```

The [association rule](triplets.md#combine-with-a-calibrated-run) decides which proposals share evidence, which positions to update and which children to add. Those decisions use the original scores and remain the same at every weight. The weight changes only the combined score and review order. The result retains `score_before_triplets` and `triplet_score`.

Let `p` be the base detector score, `q` the child score and `w` a positive, finite base weight. The combined score is `1 − (1 − p)^w (1 − q)`. For a base proposal without child support, set `q = 0`. For a newly added child, set `p = 0`. This rule ranks proposals that share measurements. It cannot tell you the probability of a collision.

For example, take two proposals with the following scores.

| Proposal | Base score | Child score | Default weight 1 | Weight 0.5 |
| --- | ---: | ---: | ---: | ---: |
| A | 0.96 | No support | 0.96 | 0.80 |
| B | 0.75 | 0.80 | 0.95 | 0.90 |

At weight 0.5, B moves ahead of A. At this weight the score of A also drops below a cutoff of 0.9. **Choose a new cutoff whenever you change the weight.** On the calibrated trajectory comparison, a cutoff of 0.5 produced 10,244 reviews with 9,670 strict matches at the default weight. Keeping that cutoff and changing the weight to 0.5 produced 10,028 reviews with 9,659 strict matches.

Omit `--base-weight` for the original rule. The selected nondefault weight is in `audit.fusion.base_weight` in `run.json`. Additional triplets without a base proposal always retain their own score.

## How sensitive is the ranking to measurement errors?

We omitted each recording from all its collision fits. Each row covers the same 10,000 prescribed mergers in recordings 260740–260744. Matching is one to one within each recording, with tolerances of two frames, 100 µm in XY and 500 µm in Z. A budget of 10,000 reviews applies to the pooled scores. Each row uses identical proposals, contact times and positions for the two weights.

| Base inputs and measurement condition | Strict AP at 1 | Strict AP at 0.5 | Matches in 10,000 reviews at 1 | Matches at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Calibrated tracks | 0.97150 | 0.97212 | 9,639 | 9,652 |
| Calibrated tracks with image features | 0.97088 | 0.97145 | 9,632 | 9,650 |
| Remove 5% of observations | 0.96082 | 0.96161 | 9,537 | 9,551 |
| Perturb diameters | 0.95703 | 0.95827 | 9,502 | 9,519 |
| All five perturbations | 0.92564 | 0.93116 | 8,991 | 9,120 |
| Updated HoloD3, historical interval | 0.91950 | 0.91935 | 9,205 | 9,212 |
| Published tracks | 0.80467 | 0.80906 | 8,067 | 8,099 |

For calibrated trajectories the first 9,000 strict matches required 9,068 reviews at the default weight and 9,035 with weight 0.5. Under all five perturbations the corresponding counts were 10,028 and 9,509, a difference of **519 reviews**. On the updated historical interval strict AP decreased slightly even though seven more contacts fell in the first 10,000 reviews. Average precision summarizes the entire ranking, so it can change in a different direction from a particular budget.

We used these development results to choose 0.5 from weights 1, 0.75, 0.5, 0.25 and 0.125. Only the second row uses [image evidence](image-training.md#what-do-images-add-after-refitting). The remaining rows combine trajectory contact timing with v4. Both detectors learned from the [calibrated 74,900 µm measurements](tracking-results.md). The last two rows use the [historical first plane](triplet-inputs.md#how-do-the-measurements-affect-learned-offsets) of 64,900 µm, with a single −10,000 µm shift of the fitted trajectory depths [before projection](depth-alignment.md). The v4 model reads the actual first plane directly.

The three perturbation rows use [the same noise generator](triplet-robustness.md#check-sensitivity-on-saved-folds) with seed 622913. We applied each change after linking, regenerated smoothed trajectories and supplied the changed raw observations to both detectors. The joint case combines missing observations, broken links, XY and depth errors and diameter variation. These controlled errors do not show how often the failures occur in the laboratory.

## Compare the rankings on your recordings

Use [a v4 fit with saved folds](triplet-offsets.md#train-and-check-the-model) and [projected trajectory folds](event-projection.md#compare-on-five-omitted-recordings) from the same recordings. Use a fresh output directory for each weight. The count limits below are for a project with 10,000 annotations.

```bash
for weight in 1 0.5
do
  python examples/compare_triplets.py --project runs/phase-training.yaml \
    --triplets models/triplets-offsets --projection runs/outer-projection \
    --base-weight "$weight" --review-budget 9000 10000 \
    --output "runs/comparison-$weight" || exit 1
done
```

When triplets were trained with a separate raw-only project, add `--triplet-project` and its original YAML file. For image proposals, use [the joint image comparison](image-training.md#reproduce-the-combined-comparison) with the same weight and review limits.

Read `metrics.combined.review_budgets.strict_3d` and `metrics.combined.review_budgets.projected` in each `summary.json`. Equal scores enter the list together, so a budget may leave reviews unused. The sections for the base method and triplets alone show the same limits. Use [the numerical record](triplet-ranking.json) for input hashes, per-recording AP, thresholds, unchanged proposal counts and results for v4 alone.
