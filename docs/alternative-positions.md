# Keep both estimates of a contact

Use `--keep-alternatives` when the time and 3D position of a merger matter and you want to inspect disagreements. The [usual combination](triplets.md#combine-with-a-calibrated-run) can replace one location with another. This option keeps every trajectory and triplet proposal at its own position and time, then lowers the score of potential duplicates.

On five synthetic development recordings, **keeping both estimates made 86 more of the 10,000 prescribed contacts reachable in 3D** at the same base weight. With a limit of 10,000 reviews, the gain was only two matches. Most of the extra matches were lower in the list. Use a review budget when you compare methods and check whether your application benefits from searching that far.

## Run on a recording

Start with the calibrated trajectory run from [the rare-collision example](rare-collisions.md#run-the-comparison). It uses [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare), the updated HoloD3 measurements and a first plane of 74,900 µm. The triplet detector reads the same raw file that the trajectory detector used for candidate geometry. Use your actual scene ID, units and optical distances. Choose `--tree-device cpu` on installations without the [native extension](performance.md#speed-up-inference-on-a-cpu).

```bash
ra3d infer-triplets --model models/contact --tracks raw.parquet --scene-id 260748 \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --base-run runs/reference --keep-alternatives --base-weight 0.2 \
  --tree-device native --cpu-threads 4 --output runs/alternatives
ra3d evaluate --predictions runs/alternatives/predictions.parquet --truth truth.csv \
  --threshold 0.9466446938004607 --review-budget 90 100 --output runs/alternatives-xy
ra3d evaluate --predictions runs/alternatives/predictions.parquet --truth truth.csv \
  --protocol 3d --frame-tolerance 2 --xy-tolerance-um 100 --z-tolerance-um 500 \
  --threshold 0.9466446938004607 --review-budget 90 100 --output runs/alternatives-xyz
```

Only the first command requires the detectors. Run the two evaluation commands if you have contact annotations in `truth.csv`. The threshold is the first complete score group that reached 90% projected recall on the five development recordings with training ranks. It is specific to this configuration. For a new setup, choose a cutoff on separate labeled recordings and check it on an empty control.

The output is a list of hypotheses. **Two nearby rows may represent the same physical merger.** Keep one-to-one matching for evaluation. When manually counting events, check the neighboring proposal before assigning another collision. The review interface shows the score before the reduction and the rank of the competing proposal when both are in the input table. Review labels remain attached to individual candidate IDs.

For v4 through v6, you can also [use measured velocity to adjust the triplet location](velocity-blend.md) before the two lists are combined. The following results use the original learned displacement.

## How the scores change

The [implementation](../src/ra3d/triplet_fusion.py) uses the final calibrated contact coordinates, including any time and depth corrections. Two proposals are neighbors when their time difference is at most five frames, their XY distance at most 350 µm and their absolute Z difference at most 2,500 µm. These are association distances. The evaluation below uses two separate matching criteria.

1. For each trajectory proposal with score `p`, compute its initial priority `a = 1 − (1 − p)^w`. The example uses the base weight `w = 0.2`. Omitting the weight gives 1.
2. For a triplet with score `q`, find the highest-scoring trajectory neighbor. Use its `a` to form `j = q + (1 − q) a`. The initial triplet priority is the geometric mean `√(q j)`. An isolated triplet keeps `q`. Even with strong trajectory support, a zero-score triplet stays at zero.
3. Find the highest initial priority in each neighborhood, including the proposal itself and neighbors from either detector. The winner keeps its priority. Every other proposal receives its initial priority times `1 − winner priority`. Apply this once, simultaneously. Equal priorities favor the earlier row, with trajectory rows first and stable descending source scores within each detector.

For example, an isolated pair of neighbors with trajectory score 0.9 and triplet score 0.8 starts at about 0.369 and 0.836. The triplet keeps its score of about 0.836 and the trajectory falls to 0.0605. The two input scores come from shared observations. The resulting priorities are for ranking and have no probability calibration.

In `predictions.parquet`, read `score_before_triplets` on trajectory rows and `triplet_score` on child rows. The `triplet_action` values are `original` and `added`, respectively. The child keeps its own parent IDs, observed child frame and any [identity score](identity-review.md). The columns `supporting_base_id`, `score_before_competition`, `competing_candidate_id` and `competing_score` explain the final `score`. The counts and tolerances are in `run.json` under `audit.fusion`.

## Does this help at a fixed review budget?

Each of the five calibrated recordings 260740–260744 supplied 2,000 simulated mergers. Both models omitted the scored recording from training. The table uses within-recording trajectory ranks. We compared several support formulas, duplicate penalties and weights on these development data and selected the geometric mean with weight 0.2. The v5 triplet model retains the [v4 contact scores](triplet-offsets.md) and adds a separate identity score.

Projected matches allow five frames and 350 µm in XY. Strict matches allow two frames, 100 µm in XY and 500 µm in Z. Each proposal and each true merger can count once per criterion. Tied score groups enter together. Average precision (AP) uses the whole ranking. The last column counts strict matches if every proposal is reviewed.

| Method | Proposals | Projected AP | Strict AP | Strict at 9,000 | Strict at 10,000 | Strict in full list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triplets | 26,541 | 0.98455 | 0.96616 | 8,970 | 9,558 | 9,692 |
| Usual combination, weight 0.5 | 151,586 | 0.99309 | 0.97212 | 8,967 | 9,652 | 9,769 |
| Usual combination, weight 0.2 | 151,586 | 0.99302 | 0.97225 | 8,973 | 9,656 | 9,769 |
| Keep both, weight 0.2 | 177,780 | 0.99387 | 0.97917 | 8,973 | 9,658 | 9,855 |

At weight 0.2, strict AP increased in all five recordings. With 2,000 reviews available separately per recording, the changes in strict matches were +2, −1, +1, +1 and −4. A pooled budget lets the number of reviews vary between recordings. At 10,000 pooled reviews, projected matches fell from 9,802 to 9,799.

With [five perturbations applied together](triplet-robustness.md#check-sensitivity-on-saved-folds), keeping both positions at weight 0.2 found 9,177 strict matches in 10,000 reviews, versus 9,120 for the usual half-weight combination. With training ranks, those counts were 9,243 and 9,244. For diameter perturbations alone with within-recording ranks, keeping both reduced the count from 9,519 to 9,507. These comparisons change both the weight and the combination rule.

## What happens when collisions are rare?

On [recording 260748](rare-collisions.md) with 100 mergers in 6,000 frames, training ranks and a 100-review budget, triplets found 90 strict matches, the half-weight combination found 91 and keeping both found 92. The last method needed 95 reviews to find 90 strict matches, one more than the half-weight method. At the example cutoff it returned 88 proposals with 88 strict matches, missing 12. It returned zero proposals on the empty recording 260747. At 0.5 the respective queue lengths were 102 and one.

For the [two contacts missing from the original strict matches](rare-collisions.md#separate-low-scores-from-missing-candidates), keeping both positions recovered the merger at frame 1,663 with a trajectory proposal at rank 99, two frames early. The triplet at the exact frame remained available at rank 157. The merger at frame 2,019 had an exact-frame triplet at rank 707, far below the 100-review limit. Both examples helped motivate this option and belong to development data.

## Runtime and reproduction

The current implementation reuses one search for both trajectory support and competition. It tests the original time, radial XY and depth limits on each pair. If a dense neighborhood would require storing more than a million candidate pairs, the code processes bounded batches instead.

| Recording | Proposals | Earlier search | Shared search | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 260740, calibrated | 35,716 | 219.1 ms | 48.3 ms | 78.0% |
| 260748, rare mergers | 18,073 | 93.4 ms | 26.3 ms | 71.9% |
| 260740, five perturbations | 94,445 | 741.9 ms | 200.6 ms | 73.0% |

These medians cover **only the combination step** on detections already in memory. Both versions keep both positions at weight 0.2. On four cores of an Intel Core i7-14700K, the shared search took less time in all 36 pairs, alternating order for 12 pairs per recording and condition after warm-up. We checked exact equality across 64 output tables, including 3,038,140 rows and their audit counts. The rows include repeated recordings under different conditions. See the [timing record](alternative-timing.json) for the input hashes and individual measurements.

For comparison, the usual half-weight rule took 42 ms and 22 ms on the first two recordings in a separate run. Keeping additional rows can still increase export and review costs. The `audit.fusion.compute_seconds` field in `run.json` times the combination on your data. To repeat the in-memory measurement after running the [trajectory and standalone triplet commands](rare-collisions.md#run-the-comparison), use the following code with those two output directories.

```python
from statistics import median
from time import perf_counter

import pandas as pd
from ra3d.config import Units
from ra3d.event_projection import DepthCalibration
from ra3d.triplet_fusion import combine_triplets

base = pd.read_parquet("runs/reference/predictions.parquet")
children = pd.read_parquet("runs/triplets/predictions.parquet")
settings = dict(
    scene_id=260748,
    units=Units(),
    calibration=DepthCalibration(74900, 74900),
    keep_alternatives=True,
    base_weight=0.2,
)
expected, counts = combine_triplets(base, children, **settings)
times = []
for _ in range(12):
    start = perf_counter()
    result, audit = combine_triplets(base, children, **settings)
    times.append(perf_counter() - start)
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert audit == counts
    del result
print(len(expected), "proposals,", round(1000 * median(times), 1), "ms")
```

Use the [saved trajectory folds](trajectory-only.md#use-training-ranks-when-collisions-are-rare) and the [saved triplet folds](triplet-ranking.md#compare-the-rankings-on-your-recordings) to repeat the pooled comparison. The following example uses a separate training project for the raw triplet inputs. Omit `--triplet-project` if the same project trained both models.

```bash
python examples/compare_triplets.py --project runs/phase-training.yaml \
  --triplet-project runs/aligned.yaml --triplets models/triplets-identity \
  --projection runs/rank-comparison --keep-alternatives --base-weight 0.2 \
  --review-budget 9000 10000 --output runs/positions-recording
```

The comparison reads the original recording ranks by default. To use the reference from each fold's training recordings, first run `compare_projection.py` with `--compare-rank-reference`, then add `--training-ranks` to the command above. Choose a fresh output directory for each run. Remove `--keep-alternatives` to isolate the effect of changing the combination rule at the same weight. See the [numerical record](alternative-positions.json) for fold hashes, per-recording scores, thresholds, transfers and the earlier comparison between the two ranking rules.
