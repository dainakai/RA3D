# Detect mergers from positions and diameters in micrometres

[Get the v0.2.0 weights and check the installation](release-0.2.0.md#downloads) · [Compare methods](comparison.md)

If you already have particle IDs, positions and diameters in µm, pass `--physical-tracks` to either detector. For a different pixel pitch, depth step or first reconstruction plane, use `--normalize` with your calibrated indices. Both options convert the measurements **before smoothing**. Neither needs a hologram, wavelength, propagation model or HoloD3 installation.

The conversion is for the **v6 fits described here**. It preserves every observation, frame number and particle ID. It does not measure missing particles or estimate the calibration of an instrument. Use the [original pipeline](reproduction.md) for paper reproduction. For raw images, [measure and link](upstream.md) with the actual instrument settings first.

## Score a table in one command

Start with the [track-only environment](track-runtime.md) or a [full installation](../README.md#install) and the [fitted model directories](combined.md#check-the-four-model-directories). The first line makes a small example without a gap between the parents and the new child. For your own recording, replace the CSV and the field, depth and frame-rate settings. Choose either detector.

```bash
python examples/make_triplet_demo.py --physical --delay 0 --output runs/direct
python -m ra3d infer-triplets --physical-tracks runs/direct/tracks.csv \
  --field-width-um 10240 --event-origin-um 0 --depth-min-um 0 --depth-max-um 102300 --fps 4000 \
  --model models/contact-delayed --onset-model models/onset --blend-velocity \
  --downrank-duplicates --output runs/direct/ranked
python -m ra3d infer-combined --physical-tracks runs/direct/tracks.csv \
  --field-width-um 10240 --event-origin-um 0 --depth-min-um 0 --depth-max-um 102300 --fps 4000 \
  --models models --output runs/direct/combined
```

With the five-recording v6 exports, each detector reports two events in `predictions.csv` from these 472 observations. Look for frames 36 and 92 at depths near 30,204 and 70,204 µm. The crossing in frame 64 should produce no event.

The conversion stays in memory. In review mode, `tracks.parquet` contains the exact normalized observations used for inference. Use that file with [inspect-contacts](contact-evidence.md). In `run.json`, `normalization.source_sha256` identifies the source CSV or Parquet file and `input_tracks_sha256` identifies its normalized Parquet representation. With `--compact`, only the predictions and report are saved. Keep the source and conversion settings to recreate the normalized file with the same environment.

If the source is a raw [link directory with sensor metadata](upstream.md#use-the-link-directory-for-collision-detection), you can convert it in the same command. For a standalone indexed table, use `--normalize --tracks raw.parquet` and supply the [field and measurement scales](#start-from-a-link-directory-or-indexed-table).

```bash
python -m ra3d infer-combined --normalize --link-run runs/42/link \
  --scene-id 42 --event-origin-um 74900 --fps 4000 --models models --output runs/42/direct
```

### Time for one recording

We timed normalization through compact output for 419,962 linked observations in 6,497 tracks, measured at 8 µm pitch and linked with physical distances. The two-command path saved a normalized directory and then read it in a second process. The single command used `--normalize` on the same link directory. The normalized input and prediction Parquet checksums matched on every run.

| Detector | Two commands | One command | Reduction |
| --- | ---: | ---: | ---: |
| Ranked triplets | 2.035 s | 1.492 s | 26.7% |
| Combined | 6.652 s | 6.055 s | 9.0% |

We report the median for each command over [six alternating pairs](normalization-timing.json) after one warm-up per method. We used four efficiency cores on an Intel Core i7-14700K, Python 3.12, the native backend and numeric models fitted on recordings 260741–44. Times include process startup, loading and conversion, input checks and writing compact results. Particle measurement and linking are excluded. Inline conversion still serializes the normalized table once in memory to identify its exact contents. Use a saved normalized directory if you plan to reuse it across detectors.

## Try a complete example

To compare several models on the same recording, save a single normalized directory with `normalize-tracks`. The first two commands work without fitted weights. This version of the example includes a delay before the second child appears.

```bash
python examples/make_triplet_demo.py --physical --output runs/metric
python -m ra3d normalize-tracks --physical-tracks runs/metric/tracks.csv \
  --event-origin-um 0 --field-width-um 10240 --fps 4000 \
  --depth-min-um 0 --depth-max-um 102300 --output runs/metric/normalized
```

Expect 470 observations in eight tracks. Two mergers occur at depths of 30,200 and 70,200 µm. Two other particles cross in projection while remaining 6,000 µm apart in depth.

With the [fitted directories](combined.md#check-the-four-model-directories) in `models/`, run either detector. The ranked triplet command uses just `contact-delayed` and `onset`.

```bash
python -m ra3d infer-triplets --link-run runs/metric/normalized \
  --event-origin-um 0 --model models/contact-delayed --onset-model models/onset \
  --blend-velocity --downrank-duplicates --output runs/metric/ranked
python -m ra3d infer-combined --link-run runs/metric/normalized \
  --event-origin-um 0 --models models --output runs/metric/combined
```

Look at `candidate_frame`, `x_um`, `y_um` and `z_um` in `predictions.csv`. To check which measurements support a proposal, use the **normalized** table for [contact inspection](contact-evidence.md) or open the run for trajectory review.

```bash
python -m ra3d inspect-contacts --run runs/metric/ranked \
  --tracks runs/metric/normalized/trajectory3d.parquet --output runs/metric/contacts
python -m ra3d review --run runs/metric/ranked
```

The review plot reports ranges in µm. Its three axes scale independently. Virtual indices cannot address the source holograms, so omit `--acquisition`. Keep the original tracks for movie reconstruction in the sensor coordinate system.

## Prepare a physical table

Use one CSV or Parquet file per recording. Each row represents one linked observation. Keep the original frame numbers across gaps.

| Column | Meaning |
| --- | --- |
| `track_id`, `frame` | Integer identifiers. Each pair must be unique. Track IDs start at zero or above. |
| `x_um`, `y_um` | Transverse positions measured from the same origin as the contact annotations. X increases to the right, Y down. |
| `z_um` | Depth in µm, increasing away from the camera. Give the origin in the same coordinate system. |
| `diameter_um` | Positive diameter in µm. Double a radius before supplying it. |
| `vx_um_frame`, `vy_um_frame`, `vz_um_frame` | Optional velocity components in µm per frame. Divide µm/s by the frame rate first. |

The converter retains optional `scene_id`, `synth_seed` and `postOutProb`. Pass a matching `--scene-id` to inference when the table identifies the recording. Remove competing pixel or slice columns, including velocities in index units. Extra annotations are left out of the normalized file.

**Pick one depth reference for the experiment.** If the input is already relative to the front of the volume, use `--event-origin-um 0`. For absolute positions with a front at 74,900 µm, use `--event-origin-um 74900`. The same particle at absolute Z = 105,100 µm then has a reported depth of 30,200 µm. Repeat the same origin at inference. Changing the first reconstructed plane alone leaves the physical reference fixed.

**Specify the observed field.** For a standalone table, set `--field-width-um` and, for a rectangle, `--field-height-um`. They are physical lengths at the particles. Supply both depth limits relative to the event origin if you know them. For a reconstruction covering 64,900 through 167,200 µm with an event origin of 74,900 µm, pass `--depth-min-um -10000 --depth-max-um 92300`. These bounds affect the trajectory model's exit feature. They never clip observations. With no bounds or recorded plane count, the exit feature uses only X and Y.

## Report depths from another origin

Score once using a fixed reference for the experiment. If you need another zero for a plot, a collaborator or a set of annotations, export the final events from that run. This works with compact and review outputs from `infer-triplets`, `infer-combined` and `infer-tracks` with event projection. You only need the original `run.json` and `predictions.parquet`.

For the [one-command example](#score-a-table-in-one-command), the origin of `runs/direct/combined` is the front of the volume. To report depths relative to a plane 20 mm inside the volume, use

```bash
python -m ra3d export-events --run runs/direct/combined \
  --event-origin-um 20000 --output runs/direct/at-20mm
```

The new origin uses the **same coordinate system as the original origin**. A contact at 30,204 µm now appears at 10,204 µm. Negative depths indicate positions before the new zero. If the original zero was 74,900 µm from the camera, use `--event-origin-um 0` for camera distances or `94900` for the plane 20 mm inside. A relative input with no known camera offset cannot provide an absolute camera distance.

Each row in `events.csv` and `events.parquet` uses

```text
z_um = source_z_um + (source_event_origin_um - event_origin_um)
```

Both files keep the original IDs, review ranks, scores, frames and XY positions. The command checks the prediction checksum and calibration before export and saves the source and output checksums in `export.json`. It leaves all intermediate coordinates, evidence and review labels in the original run. For another export, return to that run. For `ra3d evaluate`, use `events.parquet` and annotations expressed relative to the **new** zero. This operation cannot recover missing planes or correct a wrong pixel pitch, wavelength or reconstruction step.

In a [development check](optical-benchmark.md) on recording 260740 we exported the same ranked and combined detections at four origins (74,900, 0, 125,000 and 93,736.5 µm). At 10 µm pitch and at 8 µm with physical linking gates, all 18,853 proposals across the four source tables retained their scores, ranks, frames and IDs exactly. Converting Z back changed it by at most 1.46 × 10⁻¹¹ µm. For the 444 contacts in frames 32–2015, strict matches at 444 reviews stayed at 430 and 429 for 10 µm, and 434 and 436 for 8 µm. Event AP was unchanged for each run. See the [export checksums and round-trip errors](depth-origin-check.json).

Changing the scoring origin and running the models again can alter the result. In the 8 µm example, changing it from 74,900 to 0 µm moved 62 of 9,058 combined proposals to another frame within the evaluation window. All 444 top candidates were still present. We traced changes to tree splits on tiny axial residuals, including fits to almost perfectly linear tracks. Exporting an existing run avoids those calculations.

## Reduce sensitivity to round-off during inference

When separate teams need to **score the same observations from different depth origins**, add `--stable-depth-features` to both v6 runs. The option works with `infer-combined` and `infer-tracks`. For example, to compare the same linked table with two choices of zero, run

```bash
for origin in 74900 0; do
  python -m ra3d infer-combined --models models --normalize --link-run runs/42/link \
    --fps 4000 --scene-id 42 --event-origin-um "$origin" --stable-depth-features \
    --output "runs/42/stable-$origin"
done
```

Use the actual frame rate, a link directory with complete optical settings and origins in the same units as the first plane. Join by `candidate_id` and compare `z_um + event_origin_um`. Re-express any manual depth limits and reference labels in each run's coordinates. For a single result in several reporting systems, [export the events](#report-depths-from-another-origin) once per origin instead.

The trajectory detector fits motion on both sides of a possible merger. Linear motion can leave a tiny positive residual from floating-point arithmetic. One learned time-correction tree compared a fit error with 3.52 × 10⁻¹² µm. Translating the same observations moved the computed error from 2.17 × 10⁻¹² to 4.93 × 10⁻¹² µm and reversed the branch. With this option enabled, the detector sets the following residuals to zero before refinement and ranking.

- RMS and median absolute Z residuals below 10⁻⁸ µm.
- A difference below 10⁻⁸ µm between depths extrapolated for the same surviving track before and after contact.
- An absolute difference below 10⁻⁸ µm per frame between the two fitted Z velocities of that track.

Missing fits remain missing. The option leaves measured coordinates, velocities, differences between distinct particles and the triplet detector unchanged. The per-feature counts of residuals set to zero are in `run.json` under `audit.stable_depth_features.zeroed` for trajectory inference or `audit.trajectory.audit.stable_depth_features.zeroed` for combined inference.

We scored the same two unmodified link tables as in the export check, with the four origins and the same models. Each row below compares a new inference at zero with another at 74,900 µm, using the indicated option for **both** inferences. The columns count proposals with different final frames or different scores among identical candidate IDs in the evaluation window.

| Pitch | Stable depth features | Proposals | Frame changed | Score changed | Strict matches at 444 reviews, both origins |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 µm | Off | 7,064 | 0 | 25 | 429 |
| 10 µm | On | 7,064 | 0 | 0 | 429 |
| 8 µm | Off | 9,058 | 62 | 3,660 | 436 |
| 8 µm | On | 9,058 | 0 | 0 | 436 |

With the option on, scores and frames also agreed at 125,000 and 93,736.5 µm. Other features, smoothing and the reconstruction itself can still depend on calibration and numerical precision. These results cover two synthetic measurements of one motion sequence.

**The option is off by default.** Enabling it can change predictions from previous runs. On five full development recordings with the earlier HoloD3 measurements, we omitted each recording from all four fits and reviewed 2,000 candidates **per recording**. Both variants matched 9,691 of 10,000 contacts. On three additional development recordings with 100 contacts each, both matched 95, 93 and 92 in 100 reviews per recording. The largest absolute change in per-recording event AP was below 0.000003. This check measures stability. It does not establish an accuracy gain. See the [per-recording comparisons and prediction checksums](stable-depth-features.json).

## Start from a link directory or indexed table

A current RA3D link directory records pitch, slice spacing and, when available, the first plane, sensor dimensions, wavelength and number of slices. With complete [HoloD3 metadata](optical-settings.md), RA3D calculates the field size and the depth of the first and last planes relative to the chosen origin. You can give a narrower pair of depth bounds for a known usable interval. Specify the camera frame rate yourself.

If you have per-frame measurements and want to fix the physical distances used to assign track IDs, [apply physical gates during linking](upstream.md#keep-the-tracking-distances-fixed-in-micrometres). Normalization preserves previously assigned IDs.

```bash
python -m ra3d normalize-tracks --link-run runs/42/link --event-origin-um 74900 \
  --fps 4000 --output runs/42/normalized
```

For an older link receipt, supply missing dimensions explicitly. For example, a 1280 × 960 array with an 8 µm object-plane pitch covers 10,240 × 7,680 µm. For the reconstruction interval above, use the following alternative and then run inference.

```bash
python -m ra3d normalize-tracks --link-run runs/42/link \
  --event-origin-um 74900 --field-width-um 10240 --field-height-um 7680 \
  --depth-min-um -10000 --depth-max-um 92300 --fps 4000 --output runs/42/normalized
python -m ra3d infer-combined --models models --link-run runs/42/normalized \
  --scene-id 42 --event-origin-um 74900 --output runs/42/combined
```

With a standalone [indexed table](custom-data.md#trajectory-table-and-units), replace `--link-run runs/42/link` in the first command with `--tracks raw.parquet --pixel-pitch-um 8 --slice-spacing-um 100 --measurement-first-plane-um 64900`. Supply the effective pitch at the particles after magnification, binning and resizing. If the two transverse pitches differ, convert each axis to µm yourself and supply a physical diameter.

For separate trajectory inference, run `smooth` on `normalized/trajectory3d.parquet`, then pass the smoothed file to `infer-tracks --tracks`, the **same normalized directory** to `--link-run`, and the chosen `--event-origin-um`. A smoothed file from the original sensor grid is incompatible even if all track IDs match.

## How the conversion works

For indexed input with pitch *p*, slice step *s*, first plane *F* and event origin *O*, the physical quantities are

| Quantity | Indexed input | Physical input |
| --- | --- | --- |
| X and Y | `x × p`, `y × p` | `x_um`, `y_um` |
| Relative depth Z | `(z − 1) × s + (F − O)` | `z_um − O` |
| Diameter D | `diameter_px × p` | `diameter_um` |

The model receives `X / 10`, `Y / 10`, `1 + Z / 100` and `D / 10` in floating point. The constants reproduce the units used to fit the supplied models. No rounding or interpolation onto pixels occurs. A transverse coordinate of zero stays zero. The older [from_physical helper](custom-data.md#trajectory-table-and-units) adds one pixel by default for distances measured from the first pixel center.

This step matters because smoothing and the trajectory model use changes in slice and pixel units as well as physical distances. Correcting only the final Z label leaves those features on the wrong scale. In the normalized path the exit score rises within 50 µm of a side or 250 µm of a known depth limit. The two transverse dimensions enter the triplet, trajectory and refined contact features separately.

The output `ra3d_link.json` records the virtual grid at the top level and the source scales, input checksum, physical field, frame rate and event origin under `normalization`. Inference verifies the Parquet checksum, checks explicit overrides and copies the normalization record into `run.json`. Use `--link-run` to keep that information with the data. Do not apply the source pitch or first plane a second time.

## Match an independent conversion to micrometres

Use `--via-micrometres` when another group scores a physical export of **the same observations** and you work from the original sensor indices. The following example assumes the export reports depths from the front of the volume, 54,900 µm from the camera.

```bash
python -m ra3d infer-combined --link-run runs/42/link --normalize --via-micrometres \
  --event-origin-um 54900 --fps 4000 --scene-id 42 --models models \
  --output runs/42/from-indices
```

You can also add the option to `normalize-tracks` with indexed `--tracks` or a sensor `--link-run`, or to `infer-triplets --normalize`. The operation stays in memory. It does not create another file. A true `normalization.via_micrometres` in the run record identifies this choice.

By default, RA3D uses `x × (p / 10)` and preserves slice numbers exactly when the two grids coincide. With this option it first computes the physical values in the table above using double precision. It then computes `(x × p) / 10` and uses the corresponding two steps for Y, diameter, depth and any supplied velocities. The two orders can round differently. Even a small numerical change before smoothing can change the branch taken in a learned tree.

On the other side, pass the export to `--physical-tracks` and set `--event-origin-um 0` for depths already relative to that front. Use the same field, depth interval, frame rate and model settings on both sides. Compare the normalized `input_tracks_sha256` within one software environment and compare estimated contacts by `candidate_id`. Absolute calibration columns will still reflect each input's own origin.

This option cannot recover precision lost by rounding a CSV or exporting float32 values. For two different reporting origins after a single inference, use [event export](#report-depths-from-another-origin). For fitting trajectories from two different depth origins, [stable depth features](#reduce-sensitivity-to-round-off-during-inference) address a separate source of round-off.

## Check the effect of changing coordinates

We expressed the **same linked observations** ten ways on each of two development recordings. The physical field was 10,240 µm square at 4,000 frames/s and the declared depth interval was 0–102,300 µm. Eight versions used one-based slices, with pitches of 5–20 µm, steps of 50–200 µm and first planes at 52,500, 64,900 or 74,900 µm. Two used µm directly, once with absolute depth and once with depth relative to the front. We reran automatic smoothing from each raw table for the trajectory and combined models.

The table counts one-to-one matches within two frames, 100 µm in XY and 500 µm in Z. The two direct columns use the indexed input with its correct calibration. Moving the first plane from 74,900 to 64,900 µm adds 100 to each slice number at a 100 µm step. All original observations remain available, even those outside the example reconstruction window. The last column gives the result for **each of the ten converted inputs**.

| Recording and review budget | Detector | Direct, 74,900 | Direct, 64,900 | Normalized |
| --- | --- | ---: | ---: | ---: |
| 260740, 2,000 reviews | Trajectory | 1,671 | 1,479 | 1,671 |
| | Ranked triplets | 1,937 | 1,937 | 1,937 |
| | Combined | 1,955 | 1,926 | 1,955 |
| 260748, 100 reviews | Trajectory | 75 | 58 | 75 |
| | Ranked triplets | 92 | 92 | 92 |
| | Combined | 93 | 92 | 93 |

Recording 260740 was used to fit these weights. Recording 260748 was used for development. The review budgets equal the numbers of prescribed mergers. This test isolates coordinate sensitivity. See the [independent evaluation](validation-results.md) for accuracy on new data with the reference optical setup.

For a local check, re-express the same `tracks.csv` with a second first plane, change the metadata with it and keep the field, origin, labels and frame rate fixed. Compare the [review counts](choose-detector.md) after each full run. The [per-encoding results](coordinate-check.json) include checksums, proposal counts and the largest absolute score difference among common proposals. The largest input round-trip difference was below 3 × 10⁻¹¹ µm. Floating-point differences can still move an observation across a tree threshold. One encoding of 260748 yielded an extra low-ranked trajectory proposal. Equal review counts do not imply identical output files.

To compare two calibrated results for the same motion, [match the proposed contacts in space and time](event-agreement.md). You can do this even when the tracker assigned different particle IDs.

## What still depends on the experiment

Changing how you express fixed measurements tests coordinate handling. A change in wavelength, pixel sampling, reconstruction range or noise can change which particles were measured, their diameter bias, depth errors and the continuity of the tracks. No conversion of the surviving rows can recover a missed parent. A changed frame rate also changes the physical durations of the learned frame windows. Supplying `--fps` records the correct rate and keeps velocity diagnostics consistent. It does not resample time.

Before using the scores as a counting rule on another instrument, compare [detection and tracking quality](validation-inputs.md), review labeled contacts at both ends of the volume and check a [fixed review budget](choose-detector.md) on separate recordings. Include difficult crossings and a control with no mergers. Report the common depth interval separately from gains due to additional coverage.

For a [comparison using four freshly measured sets of tracks](optical-transfer.md#can-i-discard-the-optical-settings-after-calibration), we converted each set to a six-column Parquet file. Within each setting, passing the physical file or the calibrated link directory gave the same first 100 candidate IDs in the same order. Optical changes between measurements still affected which mergers appeared.
