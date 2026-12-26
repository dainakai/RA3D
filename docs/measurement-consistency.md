# Check the measurements before linking

After [measuring a sequence with HoloD3](upstream.md), check how much the depth and diameter estimates fluctuate between frames. This is useful when trying a new pixel pitch, wavelength or reconstruction interval and you have no reference labels. Both sets of measurements come from the **same detections**. The check needs no fitted collision models, tracking installation or image files.

## Run the comparison

Use a complete measurement directory containing `particles_3d.csv`, `frame_stats.csv` and `pipeline_summary.json`. The particle table must contain both the original and rim-corrected estimates. For example, after [measuring the recording](optical-settings.md) in `runs/42/measurement`, run

```bash
python -m ra3d check-measurements --particles runs/42/measurement \
  --max-step-um 80 --min-second-um 100 --output runs/42/consistency.json
```

Choose `--max-step-um` from the largest transverse step you want to follow. A particle moving at 0.32 m/s in the image plane covers 80 µm per frame at 4,000 frames/s. Set `--min-second-um` to exclude crowded neighborhoods. The command uses measured XY positions in µm. Keep both distances fixed for the same motion and frame rate across cameras.

The report includes the measurement and frame ledger checksums. Check `observations`, `populated_frames`, `empty_frames` and `isolated_adjacent_pairs` first. A count of zero with null percentiles means that no observations met the criteria. Missing estimates or a discrepancy between the table and frame ledger produce an error.

## What is being compared?

1. For each pair of consecutive frames, find mutual nearest neighbors using only `x_um` and `y_um`. At both ends, the distance to a second neighbor must be at least twice the step and at least `--min-second-um`. A missing frame breaks the path.
2. On each three-frame path, compare the absolute second difference `|z(t+1) − 2z(t) + z(t−1)|` in µm. This vanishes for uniform axial motion even if the particle is moving quickly. A fixed depth offset cancels. The two estimates use `z_um` and `rim_z_um`.
3. For diameters, use the absolute change between consecutive frames. Count each step belonging to a three-frame path once. A four-frame path contributes two depth comparisons and three diameter comparisons. The two estimates use `final_diameter_um` and `rim_diameter_um`.

Each metric gives the median, 95th and 99th percentiles, plus the counts that decreased, stayed equal or increased after correction. Inspect the upper tail as well as the median. Errors in XY association, real acceleration, changing apparent diameter and collisions can all increase these differences. Fast or crowded tracks are less likely to qualify.

## An example with known particle motion

For the [reference measurement](optical-benchmark.md) of development recording 260740, the command used 413,460 detections across 2,048 frames. It found 353,590 isolated adjacent pairs. The table shows results on paths that lasted at least three frames.

| Quantity in µm | Comparisons | Original median | Corrected median | Original 95th percentile | Corrected 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Absolute depth second difference | 338,853 triples | 10.25 | 9.72 | 56.44 | 50.23 |
| Absolute diameter change | 348,101 distinct steps | 0.728 | 0.629 | 2.874 | 2.432 |

**Smoother estimates can still be further from the true value.** We checked this by shortening the reconstruction interval from 0–102.3 mm to 20–82.3 mm while keeping the same holograms. We used the synthetic labels to match detections to particle centers one-to-one within 80 µm in XY. We then retained only steps with the same true particle at both ends. Each row below uses the same steps for the temporal comparison and the absolute error. The error for each step is the mean of the two absolute diameter errors at its endpoints.

| True depths relative to the shorter scan | Steps | Median diameter change, original → corrected (µm) | Mean absolute diameter error, original → corrected (µm) |
| --- | ---: | ---: | ---: |
| Both endpoints inside | 218,482 | 0.722 → 0.624 | 1.132 → 1.011 |
| Both outside | 95,801 | 3.441 → 3.391 | 55.566 → 56.297 |
| One on each side of a boundary | 17 | 1.185 → 0.948 | 0.780 → 0.588 |
| All matched steps | 314,300 | 0.988 → 0.868 | 17.724 → 17.863 |

The out-of-range particles still cast patterns on the detector. A stable diameter estimate from those patterns can be badly biased. Check the physical extent of the illuminated volume and the reconstruction interval independently. For an accuracy study, use known particle positions, diameters and [independently identified contacts](custom-data.md).

The [measurements and errors for all nine configurations](measurement-consistency.json) distinguish the unlabelled comparison, errors on all matched observations and the same-particle subset above. These configurations share one synthetic motion sequence. The consistency measures alone cannot establish tracking accuracy, collision precision or recall.

## Does the correction recover more collisions?

For each of the [nine synthetic measurements](optical-benchmark.md), we linked the same detections twice using the original and corrected columns from one HoloD3 output. On the reference setup the correction reduced mean absolute depth error by 0.96 µm. The ranked detector found one additional contact in total and the combined detector found one fewer. At 532 nm the combined detector gained three contacts and lost none. The depth error fell in all nine comparisons, but the combined detector recovered more contacts in five, the same number in one and fewer in three.

Each arrow goes from **original to rim-corrected**. Both estimates use the same measured XY positions, the same assigned truth IDs and the same reference labels. For depth error the denominator is the number of [matched particle centers](optical-benchmark.md#measure-particle-recovery-and-continuity-separately) in that configuration. A retained pair is a true particle observed 100 frames apart with the same track ID at both ends. Eligible pairs have both endpoints matched, irrespective of the ID assigned by the tracker.

| Configuration | Mean absolute Z error (µm) | Retained pairs | Eligible pairs | Ranked hits | Combined hits | Combined gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 134.83 → 133.87 | 181,587 → 181,536 | 189,347 | 429 → 430 | 430 → 429 | +2 / −3 |
| 532 nm | 129.53 → 128.56 | 180,764 → 180,763 | 190,409 | 426 → 428 | 427 → 430 | +3 / −0 |
| Camera 20 mm closer | 135.62 → 134.72 | 180,169 → 180,182 | 189,456 | 429 → 430 | 430 → 431 | +3 / −2 |
| 8 µm pitch | 104.65 → 103.97 | 178,637 → 178,636 | 190,016 | 432 → 434 | 435 → 436 | +1 / −0 |
| 50 µm depth step | 134.77 → 133.81 | 181,492 → 181,442 | 189,346 | 429 → 431 | 430 → 429 | +2 / −3 |
| 200 µm depth step | 134.52 → 133.55 | 181,618 → 181,567 | 189,344 | 430 → 430 | 430 → 430 | +2 / −2 |
| Shorter range | 3,210.81 → 3,205.85 | 164,312 → 164,346 | 172,234 | 292 → 293 | 296 → 297 | +2 / −1 |
| Wider range | 131.56 → 130.64 | 180,671 → 180,676 | 188,970 | 427 → 426 | 427 → 429 | +3 / −1 |
| Conventional projection | 134.55 → 133.52 | 181,662 → 181,612 | 189,347 | 430 → 429 | 430 → 429 | +3 / −4 |

Each detector had 444 reviews for the same 444 annotated mergers. A hit requires a one-to-one match within two frames, 100 µm in XY and 500 µm in depth. In the 200 µm step experiment, the combined detector found 430 contacts either way. Two new hits replaced two old ones. The [paired results](rim-comparison.json) include the common hits, gains, losses, average precision over the full ranking and input and prediction fingerprints. Each row reuses the same motion sequence, so do not pool the nine rows as independent trials.

To repeat this comparison, [measure once](optical-benchmark.md#recreate-the-acquisition-settings). Run linking and collision inference twice in separate directories. Use `--estimates original` for refined slices and the original diameter, then `--estimates rim` for corrected depth and diameter. Use `--compact --physical-gates --depth-repair split` in both cases. At 10 µm pitch the physical distances are already the defaults. The 8 µm row uses the [physical tracking control](upstream.md#keep-the-tracking-distances-fixed-in-micrometres). Keep the four fits trained on 260741–44, event origin and normalization settings fixed. Check the `row_id` values in both `row_map.parquet` files before attributing a tracking change to the correction.
