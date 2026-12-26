# What changes when HoloD3 measures the same holograms again?

On the **6,000 released image pairs from 260745**, replacing the historical particle measurement and linking pipeline raised the number of strict 3D matches in 2,000 reviews from **1,544 to 1,842**. Moving the reconstruction interval to cover the far end of the simulated volume brought the count to **1,922**. The second step helped almost entirely at depths outside the historical interval.

We used the same [ranked triplet detector](validation-results.md#a-new-draw-with-2000-mergers) throughout. The model was fitted on five other recordings measured with the updated, shifted configuration. These results describe how that fitted detector responds to its inputs. For the effect of changing only the rim correction and splitting policy on fixed detections, use the [four-way development comparison](tracking-results.md#how-do-correction-and-splitting-affect-ranked-triplets).

## First locate the particles

All three inputs use a 10 µm pixel pitch and 1,024 planes at 100 µm spacing. The event origin is the front of the simulated volume, 74,900 µm from the reference camera.

| Input | First and last plane from camera | Measurement and linking |
| --- | --- | --- |
| Published | 64,900 to 167,200 µm | Raw trajectories released with the paper |
| Updated, original range | 64,900 to 167,200 µm | [HoloD3](upstream.md) phase overlap, 56-tap projection, corrected depth and diameter, Linker split repair |
| Updated, shifted range | 74,900 to 177,200 µm | Same updated pipeline, reconstructed from the new first plane |

We passed each measurement's actual first plane and the common event origin to the detector. Shifting the reconstruction interval requires a fresh measurement. It changes which particles come into focus. [Translating an existing prediction](depth-alignment.md) can correct a known coordinate offset but cannot restore missing observations.

The historical interval extends 92,300 µm behind the front of the volume. For each run, we matched contacts across the whole recording and then grouped the matched **true mergers** by depth. No depth group received its own quota.

![Among 1,910 mergers in both ranges the three runs matched 1,542, 1,838 and 1,832. Beyond the original range they matched 2, 4 and 90 of 90.](validation-depth.svg)

| Input | Strict matches in 1,800 reviews | Strict in 2,000 | Projected in 2,000 | Strict AP | Matches / reviews at fixed cutoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | 1,496 | 1,544 | 1,684 | 0.79017 | 1,189 / 1,237 |
| Updated, original range | 1,771 | 1,842 | 1,901 | 0.92332 | 1,734 / 1,751 |
| Updated, shifted range | 1,798 | 1,922 | 1,940 | 0.97152 | 1,822 / 1,824 |

With a limit of 2,000 reviews and the original optical range, updating the pipeline gained **311** strict matches and lost **13**. Shifting the range then gained **106** and lost **26**. Of the 106 newly matched mergers, 86 lay beyond the historical limit. Within the common depth range the shift gained 20 and lost 26. It would be misleading to expect the full improvement in an experiment whose original reconstruction already covers the particles.

Strict matching permits two frames, 100 µm in XY and 500 µm in depth. Projected matching permits five frames and 350 µm in XY without a depth test. Both use one-to-one assignments. The original paper image detector is a separate [comparison on the same updated tracks](validation-results.md#reprocessing-the-published-images).

## What happened to depth and diameter errors?

We independently assigned detections to truth in each frame using an eight-pixel XY gate. The assignment maximizes the count before minimizing distance. All three pipelines matched the **same 1,152,367 truth observations** used in this table. Each error is the mean absolute difference in µm. The three-way intersection excludes missed observations and has its own denominator.

| Truth observations | Count | Published depth | Updated depth, original range | Updated depth, shifted | Published diameter | Updated diameter, original range | Updated diameter, shifted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All common | 1,152,367 | 1,157.98 | 619.30 | 102.10 | 5.53 | 5.56 | 1.58 |
| Inside both ranges | 1,064,342 | 331.37 | 100.92 | 101.66 | 3.05 | 1.62 | 1.62 |
| Beyond the original limit | 88,025 | 11,152.71 | 6,887.12 | 107.46 | 35.51 | 53.17 | 1.11 |

Inside the common interval, the updated pipeline improved both depth and diameter. Beyond the original limit, the updated diameter error **increased** from 35.51 to 53.17 µm until we shifted the range. A good mean error near the center of a volume can hide poor estimates close to a reconstruction boundary.

## Does the tracker keep the same particle ID?

Each possible pair consists of two simulated observations of the same particle at the specified separation. A correct pair requires both observations to be matched and assigned the same track ID. The denominator here includes missed endpoints. The same observation can participate in several pairs, and equal endpoint IDs do not rule out a gap or an intermediate swap.

| Separation | Possible pairs | Published recall | Updated, original range | Updated, shifted range |
| --- | ---: | ---: | ---: | ---: |
| 1 frame | 1,191,608 | 93.785% | 93.841% | 93.823% |
| 10 frames | 1,117,409 | 91.907% | 92.069% | 92.003% |
| 30 frames | 959,281 | 91.187% | 91.576% | 91.411% |
| 100 frames | 563,778 | 89.376% | 90.272% | 90.134% |

At 100 frames, the three methods retained 503,885, 508,936 and 508,153 pairs. Shifting the updated range gave up 783 pairs while recovering 80 additional strict contacts. Tracking continuity and collision localization answer different questions. Restricting the denominator to the 529,321 pairs with both endpoints detected by all three methods gives 94.47%, 95.54% and 95.27% retention.

### Coverage on each evaluation recording

The table below uses **all matched observations in each shifted-range run**. For 260745 that changes the depth error from 102.10 µm on common observations to 129.79 µm on all observations matched by this run. The denominator for coverage is the number of in-volume truth observations. Linked detections can include particles outside the volume.

| Recording | Matched / truth observations | Depth MAE (µm) | Diameter MAE (µm) | Correct / possible pairs at 100 frames | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260745 | 1,160,042 / 1,200,000 | 129.79 | 1.65 | 508,153 / 563,778 | 90.134% |
| 260746 | 1,160,463 / 1,200,000 | 123.60 | 1.61 | 508,688 / 565,105 | 90.017% |
| 260756 | 593,782 / 600,000 | 51.38 | 1.16 | 366,669 / 381,361 | 96.147% |
| 260749 | 1,176,002 / 1,200,000 | 94.07 | 1.17 | 695,123 / 748,642 | 92.851% |
| 260753 | 1,743,808 / 1,800,000 | 132.99 | 1.21 | 997,124 / 1,126,344 | 88.527% |

## How long did the measurement take?

For 260745, HoloD3 took **484.62 s** with the shifted range, full linking took **247.05 s**, and automatic smoothing took **13.40 s**. The original-range control took **573.63 s** for detection and **232.68 s** for linking. It used the raw-track detector and required no smoothing. These are single wall times for separate stages on a machine with an RTX 4080 SUPER and Core i7-14700K. Other work ran concurrently. They cannot establish a speed effect of changing the first plane.

[Collision prediction time](validation-results.md#how-long-did-prediction-take) starts after measurement and linking. The later option [`ra3d link --compact`](upstream.md#save-linked-observations-without-the-per-track-csv-files) skips redundant file exports and was evaluated separately.

## Reproduce the comparison

1. [Measure the released images twice](validation-protocol.md#reproduce-the-particle-comparison-on-the-released-images). Keep the published raw trajectories as a third input.
2. Use [ranked triplets](triplet-duplicates.md#run-it) with the same v6 and onset weights on all three tables. Set `--event-origin-um 74900` for all three and `--measurement-first-plane-um` to the actual first plane from the table above. Keep velocity blending and duplicate ranking on throughout.
3. [Compare the saved predictions](validation-protocol.md#compare-the-saved-event-tables) against the released event labels with 1,800 and 2,000 reviews and the fixed `onset_ranked_triplets` cutoff. Run the particle audit after prediction. Never use validation particle identities for training.
4. In the [recording details](validation-records.json), read `recordings.260745.first_plane_contrast.by_depth` for the paired count changes. For the particle audit under `particle_tracking.methods`, the names `frozen`, `control` and `phase` correspond to published, updated original range and updated shifted range. The [event results](validation-points.csv) use `published`, `control` and `aligned`.

The [plotting script](../examples/plot_validation_depth.py) uses only the aggregate recording details. Run it from the source checkout.

```bash
python examples/plot_validation_depth.py --output depth-comparison.svg
```
