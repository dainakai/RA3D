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
