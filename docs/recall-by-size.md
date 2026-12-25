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
