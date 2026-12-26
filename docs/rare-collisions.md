# How many reviews do rare collisions require?

For the current detector, see [three new recordings with 100 mergers each](validation-results.md#when-only-100-mergers-occur). They use the review limits and cutoffs fixed during development. The comparison below explains the earlier model choices.

On a synthetic recording with 100 prescribed mergers, **the raw-track triplet detector returned 88 proposals at its original cutoff. All 88 matched a merger in 3D.** It missed the other 12. Allowing 100 reviews raised that count to 90 strict matches. The half-weight combination with the trajectory detector found 91 strict matches in 100 reviews.

These results describe one development recording. Begin with [triplets](triplets.md) if you have raw linked tracks and want a short queue. If you have smoothed tracks as well, compare the [combined ranking](triplet-ranking.md) under the same review budget. A low count on an [empty control](performance.md#what-happened-with-no-prescribed-mergers) alone cannot establish sensitivity.

In a [later comparison on this recording](triplet-delays.md#combining-detectors-and-reviewing-rare-events), keeping both candidate positions gave 92 strict matches in 100 reviews. Training for delayed child observations left that count unchanged.

For the v6 triplet model, see [the same review budget at three particle densities](particle-density.md). That comparison includes the new cutoffs, the transfer of trajectory ranks and the effect of combining the two detectors.

## Keep the cutoff fixed

We chose each detector's cutoff on five earlier recordings with 2,000 mergers each. We used the highest cutoff that matched at least 9,000 of 10,000 mergers in XY. Each recording was omitted from all fits used to score it. We then trained on all five and applied the cutoffs unchanged to development recording 260748, with 100 mergers in the same number of frames. The [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare) option used the same cutoffs as recording ranks. We selected this option after seeing the earlier merger-free control and fixed it before scoring this recording.

Each proposal can match one event and each event can match one proposal. Projected matching allows five frames and 350 µm in XY, without a depth limit. Strict matching allows two frames, 100 µm in XY and 500 µm in depth. Unmatched proposals and missed mergers in the table use the projected rule. The final column counts strict matches in the same queue.

| Detector | Ranks | Cutoff, rounded | Reviews | Projected matches | Unmatched | Missed | Strict matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trajectory v6 | Recording | 0.605273 | 601 | 91 | 510 | 9 | 76 |
| Trajectory v6 | Training | 0.605273 | 96 | 84 | 12 | 16 | 75 |
| Triplets v4 | — | 0.931291 | 88 | 88 | 0 | 12 | 88 |
| Combined, weight 1 | Recording | 0.995148 | 98 | 91 | 7 | 9 | 88 |
| Combined, weight 1 | Training | 0.995148 | 87 | 87 | 0 | 13 | 85 |
| Combined, weight 0.5 | Recording | 0.985192 | 91 | 90 | 1 | 10 | 88 |
| Combined, weight 0.5 | Training | 0.985192 | 88 | 88 | 0 | 12 | 88 |

Switching trajectory v6 to training ranks removed 498 unmatched proposals at the cost of seven projected matches. All seven lost matches were among the 50 events sampled by diameter and motion strata. The number recovered among the other 50 stayed at 47. This split is too small to assign a cause. Compare both missed events and false proposals on your own recordings.

## Keep the review budget fixed

If you have time to review 100 proposals, take the largest prefix of the ranked queue within that budget, keeping ties together. The first two numeric columns below count hits at this limit. Average precision (AP) uses the full ranking and interpolated precision. The last column shows how many mergers could be matched in 3D if every proposal were reviewed.

| Detector | Ranks | Projected hits | Strict hits | Projected AP | Strict AP | Strict matches across all proposals |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Trajectory v6 | Recording | 85 | 75 | 0.8600 | 0.7225 | 78 |
| Trajectory v6 | Training | 85 | 75 | 0.8919 | 0.7501 | 79 |
| Triplets v4 | — | 93 | 90 | 0.9464 | 0.9234 | 94 |
| Combined, weight 1 | Recording | 91 | 88 | 0.9446 | 0.9023 | 92 |
| Combined, weight 1 | Training | 94 | 91 | 0.9528 | 0.9079 | 92 |
| Combined, weight 0.5 | Recording | 94 | 91 | 0.9495 | 0.9094 | 92 |
| Combined, weight 0.5 | Training | 94 | 91 | 0.9534 | 0.9101 | 92 |

Triplets produced 966 proposals in total. The combined lists contained 17,119. Combining can change the estimated time and position or leave weak child proposals out. On this recording, reviewing every combined proposal could recover two fewer strict matches than reviewing every triplet proposal. Changing the ranking alone cannot recover an event for which no proposal passes the matching rule.

## Separate low scores from missing candidates

Of the 12 strict matches missed at the triplet cutoff, six appeared lower in the queue and six had no matching proposal. Two examples show why a broader search may matter when you need precise 3D contacts. Both compare the standalone triplet queue with the half-weight combination using training ranks.

| Simulated contact | Standalone triplets | Combined list |
| --- | --- | --- |
| Frame 1,663 | The proposal ranked 99th was three frames early. A second proposal ranked 144th had the correct frame and an XY error of 43.8 µm. | The earlier estimate moved to rank 93. The estimate at the correct frame was absent. Only the projected criterion was met. |
| Frame 2,019 | A proposal at rank 522 had the correct frame, an XY error of 40.3 µm and a depth error of 33.9 µm. Its score was 0.0036. | The first projected match, at rank 3,487, was more than 66 mm away in depth. No proposal satisfied the strict 3D criterion. |

The second example also illustrates why projected recall can be optimistic when reviewing a long list. XY agreement allows a detection from another depth. Use the strict matching rule when the location along the optical axis matters.

The optional [ranking that keeps both positions](alternative-positions.md#what-happens-when-collisions-are-rare) retains strict matches for both examples. With training ranks, the first matching proposals were at ranks 99 and 707. Only the first fit within a budget of 100 reviews.

## Run the comparison

Use the [training reference](trajectory-only.md#use-training-ranks-when-collisions-are-rare) for the same v6 model and the [triplet model with contact corrections](triplet-offsets.md). The [v5 identity model](identity-review.md) adds a separate identity score and keeps the v4 collision ranking. Here `raw.parquet` and `smooth.parquet` have identical observation keys. Use the actual scene ID, pixel pitch, slice spacing, frame rate and depth calibration for new data. These commands use the simulated defaults of 10 µm per pixel, 100 µm per slice and 4,000 frames per second. They assume the [optional CPU extension](performance.md#speed-up-inference-on-a-cpu). Replace `native` with `cpu` for a portable install.

```bash
ra3d infer-tracks --model models/trajectory --rank-reference models/ranks \
  --tracks smooth.parquet --candidate-tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 --blend-xy \
  --tree-device native --cpu-threads 4 --output runs/reference
ra3d infer-triplets --model models/contact --tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --tree-device native --cpu-threads 4 --output runs/triplets
ra3d infer-triplets --model models/contact --tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --base-run runs/reference --base-weight 0.5 \
  --tree-device native --cpu-threads 4 --output runs/combined
ra3d evaluate --predictions runs/combined/predictions.parquet --truth truth.csv \
  --threshold 0.9851922933657167 --review-budget 90 100 --output runs/xy
ra3d evaluate --predictions runs/combined/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --threshold 0.9851922933657167 --review-budget 90 100 --output runs/xyz
```

Read `locked` and `review_budgets` in each `metrics.json`. To use recording ranks, omit `--rank-reference models/ranks`, write a new base run and pass it to `--base-run`. Use an exhaustive [event table](custom-data.md) for evaluation. Choose new cutoffs using separate labeled recordings from your instrument.

## What the comparison covers

The [simulator](simulation.md) kept 200 nominal particles per frame for 6,000 frames, or 1.5 seconds. It disabled natural mergers and prescribed 50 empirical chase events and 50 events stratified by diameter, relative speed and impact parameter. Those 50 stratified events cover only four size pairs. Across all 100 events the smallest incoming diameter was 92.9 µm and the smallest increase over the larger parent's diameter was 9.4 µm. **This recording gives no evidence about mergers with much smaller partners or barely detectable growth.** The recording changes both the event count and the particular sample of collisions.

HoloD3 revision `f5d48dc` used `phase-overlap-i56`, YOLO and rim-corrected depth and diameter. The first plane and event origin were 74,900 µm. Linker `633c182` with split depth repair produced 1,217,482 linked observations. The trajectory detector also used automatically smoothed observations. The [numerical record](rare-collisions.json) includes full-precision cutoffs, the second threshold chosen with training ranks, input and model hashes, coverage counts and overlaps in matched events.
