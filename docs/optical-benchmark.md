# What changes when you measure the same particles twice?

For a new instrument, first check whether its reconstruction covers the contacts you want to count. In this synthetic experiment, **shortening the depth range cut the number of matched collisions from 429 to 297 in 444 reviews**. Within the interval covered by both reconstructions, the same detector found 287 and 293 of the 298 contacts. Most of the loss came from the excluded depths.

We kept the particle motion fixed and used two types of comparisons. For wavelength, camera distance and pixel pitch we rendered new holograms of the same particle states. For the reconstruction interval, slice spacing and projection algorithm we reprocessed identical images. [Expressing saved observations in different units](physical-tracks.md#check-the-effect-of-changing-coordinates) tests a third question and does not involve optics.

A [second experiment on 100 mergers](optical-transfer.md) separates the effect of a coarser pitch from simultaneous changes in wavelength, camera distance and depth sampling. It also checks how many reviews the same score cutoff produces.

## How many mergers did we recover?

We used the first 2,048 pairs of development recording 260740. The detectors, onset model and rank reference were fitted on the other four development recordings, 260741–44. All runs use the same weights. The experiment measures sensitivity to acquisition settings on **one synthetic motion sequence**. For an independent check of collision performance on separate motion sequences, see the [independent evaluation with the earlier HoloD3 revision](validation-results.md).

We scored truth and predicted contact frames 32 through 2015, leaving 32 frames of context at each end. The 444 annotated mergers were matched one-to-one within two frames, 100 µm in XY and 500 µm in Z. The table reports strict matches after 444 reviews per model, plus average precision (AP) over the entire ranking. The last two columns compare the combined detector's matched truth IDs with the reference. Both detectors use [normalized inputs](physical-tracks.md).

| Measurement | Ranked | Ranked AP | Combined | Combined AP | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 430 | 0.9711 | 429 | 0.9701 | – | – |
| 532 nm | 428 | 0.9739 | 430 | 0.9747 | 8 | 7 |
| Camera 20 mm closer | 430 | 0.9776 | 431 | 0.9745 | 7 | 5 |
| 8 µm pitch | 433 | 0.9803 | 436 | 0.9861 | 9 | 2 |
| 50 µm depth step | 431 | 0.9711 | 429 | 0.9726 | 0 | 0 |
| 200 µm depth step | 430 | 0.9698 | 430 | 0.9729 | 1 | 0 |
| Shorter range | 293 | 0.6472 | 297 | 0.6560 | 7 | 139 |
| Wider range | 426 | 0.9694 | 429 | 0.9700 | 7 | 7 |
| Conventional projection | 429 | 0.9697 | 429 | 0.9736 | 2 | 2 |

At 532 nm the combined detector recovered one more merger in total. It gained eight and lost seven, leaving 422 contacts in common. Similar totals can hide changes in which events are detected. The conventional projection row changes the measurement algorithm at the reference optics and serves as a control.

At 8 µm the camera samples the same field with 1,280 pixels per side. The mean absolute depth error on the 395,913 observations matched under both settings fell from 96.02 to 82.68 µm. Using the same tracking distances in pixels changed their physical length. With that setting, 100-frame identity retention fell from 179,769 to 175,081 of 186,993 common endpoint pairs. The combined detector still recovered seven more mergers in total.

We linked the **same 419,962 measurements at 8 µm** again with [physical tracking distances](upstream.md#keep-the-tracking-distances-fixed-in-micrometres). This changed the preceding observation of 5,836 rows and reduced the number of track IDs from 7,235 to 6,497. Among all 190,016 pairs with both endpoints detected at 8 µm, correct links rose from 177,415 to 178,636. Ranked triplets gained one match (433 to 434), while the combined detector gained one and lost one (436 in both cases). This second test changes only the assignment step. It cannot improve particle localization.

For the effect of changing just the HoloD3 depth and diameter columns, see [the comparison on identical detections](measurement-consistency.md#does-the-correction-recover-more-collisions).

## Which contacts lie near the depth limits?

We applied [one budget over the full recording](choose-detector.md#compare-two-reconstruction-ranges) and then grouped the matched events by their annotated depth. Both reconstructions used the same 74,900 µm physical origin. The shorter one began at 94,900 µm from the camera.

![The full and wider reconstructions each matched 429 of 444 contacts. The shorter range recovered 293 of 298 inside its limits and four of 146 outside.](optical-depth.svg)

Numbers inside each bar count matched mergers. The top row gives the number of annotated mergers in that depth interval. Green lines show the reconstructed depths. The [plotting script](../examples/plot_optical_depth.py) reads the aggregate counts from the [results file](optical-benchmark.json).

| Truth depth from origin | Mergers | Full range | Short range | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 20,000 µm | 81 | 79 | 2 | 0 | 77 |
| 20,000–82,300 µm inclusive | 298 | 287 | 293 | 7 | 1 |
| Above 82,300 µm | 65 | 63 | 2 | 0 | 61 |
| Entire volume | 444 | 429 | 297 | 7 | 139 |

All four matches outside the shorter interval were close to its edges. The labels were 191–486 µm beyond the nearest boundary. The estimates were within 15 µm of the boundary and within the 500 µm tolerance of the labels. They give no evidence of reliable detection far beyond the reconstructed region.

On the short-range tracks, the trajectory detector alone matched 243 events using the calibrated sensor indices and 263 after normalization before smoothing. The ranked detector matched 293 in both cases. The combination changed from 296 to 297. The physical conversion changes the scales used in smoothing, motion features and distance to the volume boundaries. Missing observations remain missing.

We also added 20 mm at both ends while keeping every reference plane. The wider range covered −20,000 to 122,300 µm from the same event origin. The combined model matched 429 of 444 contacts, gaining seven and losing seven. On the 397,108 centers matched by both reconstructions, mean absolute depth error changed from 107.77 to 109.04 µm. On this wider grid, normalization changed the trajectory detector's strict count from 367 to 398 and the combined detector’s count from 425 to 429. Extending the search can change which axial peak is selected even when the original planes remain available.

## Measure particle recovery and continuity separately

Each frame contains 200 labeled centers inside the field. We assigned measurements to them within 80 µm in XY, maximizing the number of pairs before minimizing distance. Error statistics cover matched observations. A center can have a close lateral match and a large depth error. This is especially common when the true particle lies outside the reconstructed interval.

| Measurement | Detections | Matched centers | Median absolute Z error (µm) | Mean absolute Z error (µm) | Mean absolute diameter error (µm) | Correct pairs | Conditional rate | HoloD3 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 413,460 | 398,906 | 5.53 | 133.87 | 1.36 | 181,536 | 95.87% | 232.6 |
| 532 nm | 421,617 | 399,871 | 6.36 | 128.56 | 1.36 | 180,763 | 94.93% | 206.2 |
| Camera 20 mm closer | 413,962 | 399,136 | 5.29 | 134.72 | 1.35 | 180,182 | 95.10% | 224.7 |
| 8 µm pitch | 419,962 | 399,521 | 3.35 | 103.97 | 1.27 | 177,415 | 93.37% | 525.5 |
| 50 µm depth step | 413,458 | 398,903 | 5.53 | 133.81 | 1.36 | 181,442 | 95.83% | 239.5 |
| 200 µm depth step | 413,465 | 398,905 | 5.53 | 133.55 | 1.36 | 181,567 | 95.89% | 225.6 |
| Shorter range | 388,165 | 373,259 | 10.08 | 3,205.85 | 20.05 | 164,346 | 95.42% | 189.2 |
| Wider range | 410,015 | 398,648 | 5.60 | 130.64 | 1.36 | 180,676 | 95.61% | 401.8 |
| Conventional projection | 413,462 | 398,906 | 5.52 | 133.52 | 1.36 | 181,612 | 95.91% | 185.9 |

The last column gives the elapsed time reported by HoloD3 for 2,048 pairs on an RTX 4080 SUPER. Each entry is one run. The wider reconstruction coincided with heavy disk activity, so the timing also reflects storage delays. Rendering, linking and collision inference are separate. The 8 µm case has more lateral pixels and uses a finer axial search.

The denominator for particle matches is 409,600. For continuity, we checked all 198,826 pairs of observations of the same simulated particle 100 frames apart. A correct pair requires two matched endpoints and the same assigned track ID. The conditional rate divides by the number of pairs whose endpoints were both matched. Intervening frames can contain gaps.

At 532 nm we found 965 more centers than at 632.8 nm. Among 187,619 pairs with both endpoints matched in both runs, 178,622 retained identity at 532 nm and 180,329 at 632.8 nm. The extra measurements did not lead to better continuity. Across the two reconstruction ranges, the 252,134 common center matches within the shared interval had mean absolute depth errors of 96.61 µm for the full range and 42.73 µm for the short range. These comparisons use a different denominator from the table.

## Recreate the acquisition settings

Use the [paired simulator](simulation.md#change-the-optics-while-keeping-the-same-particle-motion) with the [published training file](data.md#download-only-what-you-need) `labels/train/seed260740/particles.parquet` and `--end-frame 2048`. The example assumes the downloaded `labels/` directory is in the current directory. Adjust `P` if needed. Render all 688,464 rows, including background particles. Scale the original `x_um` and `y_um` with the effective pitch. The field is 10,240 µm square with a 15,360 µm propagation grid. Keep the cameras 21,450 µm apart, use three phase retrieval iterations and set the frame rate to 4,000 frames/s.

The physical reference uses a wavelength of 632.8 nm, a pitch of 10 µm, a 1,024 × 1,024 field, a padded size of 1,536 × 1,536 and a volume front 74,900 µm from the primary camera. The secondary plane is 21,450 µm farther away. The following commands create the four image sets. Allow space for 16,384 PNG files plus the measurements. If you only need the depth-coverage comparison, render just the first set.

```bash
P=labels/train/seed260740/particles.parquet
render_motion() {
  python examples/render_optical_sequence.py --particles "$P" --end-frame 2048 --device cuda:0 "$@"
}
render_motion --output runs/reference
render_motion --output runs/green --wavelength-um 0.532
render_motion --output runs/near --volume-front-um 54900
render_motion --output runs/fine --pixel-pitch-um 8 --image-size-px 1280 --fft-padding-side 1920
```

For the four variants below the reference row, make separate copies of `runs/reference/holod3.yaml` **in the same directory**, keeping the image paths unchanged. Use a fresh measurement directory for each run.

| Reconstruction | Start from camera (µm) | Plane count | Spacing (µm) | Projection stride |
| --- | ---: | ---: | ---: | ---: |
| Reference | 74,900 | 1,024 | 100 | 2 |
| Finer depth step | 74,900 | 2,047 | 50 | 4 |
| Coarser depth step | 74,900 | 512 | 200 | 1 |
| Shorter range | 94,900 | 624 | 100 | 2 |
| Wider range | 54,900 | 1,424 | 100 | 2 |

Use `optics.reconstruction_start_um`, `optics.slice_count`, `optics.slice_spacing_um` and `reconstruction.minip_slice_step`. The 50, 100 and 200 µm versions project the same 512 planes up to 102,200 µm from the front. The last *available* plane in the 200 µm version is also at 102,200 µm, 100 µm short of the other two. Moving the camera to 54,900 µm and extending the reconstruction to begin there are different experiments. Only the first changes the holograms.

The runs used the simulator at RA3D `71aa8c2` and the collision pipeline at `04ceec1`. The physical tracking control used `3124b2e`. The commands below use the current interface. We used [HoloD3](upstream.md) at `06da6e5`, YOLO and `--phase-overlap-scaled` with direct minimum-intensity projection. The conventional control used `--phase-overlap` at the reference settings with 56-tap interpolation. The projection stride times the slice spacing was 200 µm. We used Linker `633c182` with `--compact --estimates rim --depth-repair split`. Only the additional tracking control at 8 µm changed the assignment distances with `--physical-gates`.

For each run, use the distance from the primary camera to the particle volume as `--event-origin-um`. That is 54,900 µm for the closer camera, 74,900 µm in all other runs. For example, run the following in the [two environments](upstream.md#install-the-two-environments) with the four detector directories under `models-omit-260740`. The `--normalize` option converts the measured tracks before computing features. Omit `--tree-device native` to use the portable implementation.

```bash
H=data/upstream/holod3
M=models-omit-260740
D=runs/full
ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
  --acquisition runs/reference/holod3.yaml --phase-overlap-scaled --device cuda:0 --output "$D/phase"
ra3d link --particles "$D/phase" --estimates rim --depth-repair split --compact --output "$D/link"
input=(--link-run "$D/link" --normalize --fps 4000 --event-origin-um 74900 --scene-id 260740)
ra3d infer-triplets "${input[@]}" --model "$M/contact-delayed" --onset-model "$M/onset" \
  --blend-velocity --downrank-duplicates --tree-device native --compact --output "$D/ranked"
ra3d infer-combined "${input[@]}" --models "$M" --tree-device native --compact --output "$D/combined"
```

A fit that uses all five development scenes includes this recording. The [four model directories](combined.md#check-the-four-model-directories) must all exclude 260740 to repeat this comparison. Verify their SHA-256 digests against `model_files_sha256` in the [machine-readable report](optical-benchmark.json). That report also includes geometry, optical model fingerprints, timings, conversion checks and paired counts. Use [the paired comparison](choose-detector.md#compare-two-reconstruction-ranges) for each detector, placing the reference first. Reusing one [normalized directory](physical-tracks.md#start-from-a-link-directory-or-indexed-table) avoids repeating conversion when scoring multiple models.

The synthetic images use opaque disks, controlled propagation and registered views. Performance under aberration, misregistration, changed noise levels, other particle dynamics or a different frame rate needs a separate measurement. Use a labeled sequence from the target apparatus before setting a counting threshold.
