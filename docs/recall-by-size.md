# Which collisions does the detector miss?

Overall recall can hide a large change with droplet size. On five synthetic development recordings the [contact timing detector with position projection](event-projection.md) matched **9,029 of 10,000** collisions at the training cutoffs. When both parents were at least 200 µm in diameter, it matched **481 of 765**. Only **235 of those 765** met the tighter three-dimensional criterion at the same cutoffs.

## Count every annotated collision

Use the smaller true parent diameter at contact. For example, a 55 µm and a 210 µm droplet belong to the 50–75 µm bin. The lower bound is inclusive. Each row gives counts of matches. Divide by the truth column for recall.

| Smaller parent (µm) | Truth | Projected, selected | Projected, all | Strict, selected | Strict, all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 50 | 832 | 751 | 802 | 686 | 707 |
| 50–75 | 846 | 792 | 832 | 729 | 746 |
| 75–100 | 883 | 804 | 875 | 739 | 773 |
| 100–125 | 2,566 | 2,439 | 2,524 | 2,305 | 2,352 |
| 125–150 | 3,262 | 3,103 | 3,222 | 2,928 | 3,013 |
| 150–200 | 846 | 659 | 814 | 502 | 590 |
| 200 and above | 765 | 481 | 735 | 235 | 391 |
| **All sizes** | **10,000** | **9,029** | **9,804** | **8,124** | **8,572** |

- **Selected** includes scores at or above the cutoff estimated on the other four recordings for each [outer fold](phase-training.md#results-after-refitting-all-collision-stages). There were 9,223 reviews. The projected criterion left 194 unmatched and the strict criterion left 1,099 unmatched. An unmatched review has no known true diameter pair, so precision is reported across sizes.
- **All** uses all 151,239 proposals with their estimated positions and times unchanged. For the largest size bin, lowering the cutoff recovered another 254 projected matches. Even with every proposal available, 374 of 765 collisions lacked a strict match under this assignment.
- **Projected** allows a difference of five frames and 350 µm in XY, with no depth limit. **Strict** allows two frames, 100 µm in XY and 500 µm in Z. Matching runs separately for each criterion across the entire recording before binning. An augmenting path can reassign a proposal to preserve a one-to-one match. In ambiguous neighborhoods another maximum matching could allocate matches differently between bins.

These counts include events without usable tracks. They describe this synthetic mixture of droplet sizes, velocities and visibility conditions. They do not isolate the effect of diameter or verify the individual particle identities. Use the [identity audit](contact-timing.md#measure-time-error-on-identical-events) for the latter question.

The [combined triplet detector](triplets.md#accuracy-and-speed) recovered more of the large-parent events at these same cutoffs. The comparison also tracks the change in unmatched reviews.

## Compare detectors at the same review budget

With 10,000 reviews across the same five recordings, combining the two detectors found **121 strict matches missed by triplets alone and lost 25**. The net gain was 96. The size of the smaller droplet mattered. When it was under 50 µm, the combination gained 31 and lost two. When both parents were at least 200 µm, it gained one and lost five.

The table counts strict one-to-one 3D matches. Each method gets its own pooled limit of 10,000 proposals. We used updated HoloD3 measurements at a first plane of 74,900 µm, trajectory v6 with training ranks, triplets v5 with [velocity correction](velocity-blend.md) and the combination [keeping both positions](alternative-positions.md) at weight 0.2. Every model omitted the recording being scored. The development recordings also informed the choice of settings. The first table on this page uses different cutoffs and within-recording ranks.

| Smaller parent (µm) | True mergers | Trajectory | Triplets | Combined | Below budget cutoff | No strict match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Below 50 | 832 | 688 | 737 | 766 | 29 | 37 |
| 50–75 | 846 | 731 | 796 | 819 | 14 | 13 |
| 75–100 | 883 | 748 | 838 | 844 | 25 | 14 |
| 100–125 | 2,566 | 2,312 | 2,504 | 2,520 | 27 | 19 |
| 125–150 | 3,262 | 2,941 | 3,184 | 3,202 | 35 | 25 |
| 150–200 | 846 | 518 | 797 | 805 | 27 | 14 |
| 200 and above | 765 | 266 | 714 | 710 | 33 | 22 |
| **All sizes** | **10,000** | **8,204** | **9,570** | **9,666** | **190** | **144** |

The last two columns account for the 334 misses in the combined run. Reviewing all 177,780 proposals allowed 190 additional strict matches. The remaining 144 could not be recovered by lowering the cutoff alone. Under projected matching, the same 10,000 combined reviews matched 9,797 events. Neither matching rule checks particle identities.

The diameter increase can be small even for a real merger. In 590 events, the true child's diameter exceeded the larger parent's by less than 1 µm. Triplets matched 526 and the combination matched 560 under strict criteria. These are counts grouped by simulated truth. They do not measure the instrument's ability to resolve a 1 µm diameter change.

### Run a pooled audit

After [replaying the saved folds](velocity-blend.md#reproduce-the-comparison-on-saved-folds), pass each recording's ID, predictions and truth. A single review budget applies across the recordings. Matching stays within each recording. The cutoff comes from the scores alone, so a recording can receive more or fewer than 2,000 reviews.

```bash
args=()
for scene in 260740 260741 260742 260743 260744; do
  args+=(--scene "$scene" "runs/velocity-folds/scene$scene.parquet"
         "data/labels/train/seed$scene/collision_events.parquet")
done
python examples/recall_by_size.py "${args[@]}" --review-budget 10000 \
  --output runs/combined-size-audit
```

Repeat with `runs/velocity-folds/triplets/` or `runs/rank-comparison/training-ranks/` and a new output directory. If a tie crosses the limit, the whole group stays out. In `summary.json`, check `review_budget.unused` and `next_group_size`. Join `events.parquet` across runs by `scene_id` and `collision_event_id` to count gains and losses. The [numerical record](size-budget.json) includes file hashes, cutoffs, per-bin recall and counts with velocity correction disabled.

## Audit your own scores

Use exhaustive truth with a unique `collision_event_id`, `frame`, `parent1_diameter_um`, `parent2_diameter_um` and the three position columns `x_um`, `y_um`, `z_um`. Predictions need the same position columns plus `candidate_frame` and `score`. Use a common frame and depth origin. Supply one cutoff per recording, chosen independently of its truth. The threshold below is illustrative.

```bash
python examples/recall_by_size.py \
  --scene 42 runs/42/projected/predictions.parquet labels/42.parquet 0.6 \
  --scene 43 runs/43/projected/predictions.parquet labels/43.parquet 0.6 \
  --edges 50 75 100 125 150 200 --output runs/size-audit
```

To reproduce the table, first [project all five omitted recordings](event-projection.md). Run the following from the repository root with the example label layout.

```bash
args=()
for scene in 260740 260741 260742 260743 260744; do
  cutoff=$(python -c 'import json,sys
print(json.load(open("runs/outer-projection/summary.json"))["metrics"]["blend"]["operating_points"][sys.argv[1]]["threshold"])' "$scene")
  args+=(--scene "$scene" "runs/outer-projection/scene$scene.parquet"
         "data/labels/train/seed$scene/collision_events.parquet" "$cutoff")
done
python examples/recall_by_size.py "${args[@]}" --output runs/outer-size-audit
```

Inspect `events.parquet` for one row per annotated event, including misses, and [summary.json](recall-by-size.json) for thresholds, file hashes, counts and recalls. Empty bins have a null recall. The script retains the original row order within tied scores and includes a whole tie at the cutoff.
