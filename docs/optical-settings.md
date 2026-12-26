# Use a different wavelength, pixel pitch or depth interval

See the [paired optical measurements](optical-benchmark.md) for collision recovery, measurement errors and 100-frame tracking with different wavelengths, pitches, camera distances and reconstruction ranges. For several changes at once, [compare a fixed score cutoff and a fixed review limit](optical-transfer.md) across four systems. The [depth comparison](optical-benchmark.md#which-contacts-lie-near-the-depth-limits) separates missed coverage from errors inside the common interval.

If you already have linked positions and diameters in µm, [start with the physical table](physical-tracks.md). No laser or camera settings enter that detector. For holograms, first measure the particles on the actual optical grid, then express the measurements in the units expected by the collision models.

To try two optical systems without a recorded sequence, [render the same particle motion twice](simulation.md#change-the-optics-while-keeping-the-same-particle-motion). If you change the object-plane pixel pitch, also check [how the tracker measures a displacement](upstream.md#keep-the-tracking-distances-fixed-in-micrometres).

If you have at least three consecutive frames, [compare the original and corrected measurements](measurement-consistency.md) on the same detections. This can reveal unstable estimates. It cannot determine the true depth range of the particles.

## Check the scan before loading images

Start with the [example HoloD3 acquisition](../examples/holod3-acquisition.yaml) and a target interval from 0 to 102,300 µm. The origin in this example is 74,900 µm from the primary camera. The [standard installation](../README.md#install) already includes PyYAML. With the [track-only environment](track-runtime.md), add it with `python -m pip install 'PyYAML>=6'`. Run the following from the RA3D source directory. No HoloD3 installation, images or model weights are required.

```bash
python -m ra3d inspect-optics --acquisition examples/holod3-acquisition.yaml \
  --event-origin-um 74900 --depth-min-um 0 --depth-max-um 102300 \
  --output runs/geometry.json
```

The example preserves an earlier measurement grid. **The last 10 mm of the requested interval are missing.** The report distinguishes the following distances.

| In the report | Value in µm | Meaning |
| --- | ---: | --- |
| `optics.reconstruction_start_um` to `last_plane_um` | 64,900 to 167,200 | Camera distances for 1,024 planes, including both ends |
| `depth_min_um` to `depth_max_um` | −10,000 to 92,300 | The same planes expressed from the event origin |
| `generated_projection.last_relative_um` | 92,200 | Last plane sampled for the minimum intensity projection at stride two |
| `requested_interval.missing_far_um` | 10,000 | Part of the target beyond the last reconstruction plane |

To retain the current grid and cover the entire target, the report gives `extended_start_um` = 64,900 and `extended_slice_count` = 1,124. These are the minimum whole-plane additions at the existing spacing. If you only need the requested interval, moving the start to 74,900 while retaining 1,024 planes would give up 10 mm at the near end. Check where particles actually occur before choosing. The command leaves the YAML unchanged. Any change to the measured range requires a fresh reconstruction.

The depth limits here specify the **target** relative to the event origin. In [track normalization](physical-tracks.md), the limits describe the **observed** interval. Use the top-level limits in the report for that purpose or let RA3D read them from a link run. The model spacing in `scaled_model_spacing_um` is the nominal [HoloD3 search scale](#where-the-model-uses-wavelength). Use `optics.slice_spacing_um` for acquisition indices. If the acquisition supplies a projection, `generated_projection` is null.

Omit both requested limits to inspect only the grid. To stop a batch when the grid falls short, supply both limits with `--require-coverage` and check for a nonzero exit status. After detection, repeat the check with `--particles runs/42/measurement` and the original YAML to compare its exact checksum, camera mode, optics and any recorded phase scaling against `pipeline_summary.json`. Choose a fresh `--output` or omit it to print the result without writing a file. This checks geometry only. It cannot verify physical calibration, image registration, synchronization or particle detectability.

## Measure one image pair on a rectangular sensor

The [HoloD3 checkout used here](https://github.com/dainakai/HoloD3/tree/06da6e5b8734916fa1de33aa7973030c49e1679a/data/demo/green) contains a 768 × 640 synthetic example with 60 disks, 532 nm illumination and a pitch of 6.5 µm. After [installing both environments and the five phase files](upstream.md#install-the-two-environments), run the following from the RA3D checkout.

```bash
H=data/upstream/holod3
ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
  --acquisition "$H/data/demo/green/dual.yaml" --phase-overlap \
  --device cpu --cpu-threads 4 --limit 1 --output runs/green/measurement
ra3d link --particles runs/green/measurement --estimates rim --depth-repair split \
  --compact --output runs/green/link
ra3d normalize-tracks --link-run runs/green/link --event-origin-um 40300 \
  --fps 4000 --output runs/green/normalized
```

Check `runs/green/normalized/ra3d_link.json`. Under `normalization` the field is 4,992 × 4,160 µm. The 512 planes span 511 intervals of 60 µm, so the last relative depth is 30,660 µm. The input wavelength is recorded as 0.532 µm. The model grid at the top level uses virtual coordinates. The example frame rate is a placeholder for a single frame. Use the measured rate for a sequence.

We checked this hand-off on a CPU with the default YOLO detector and rim corrections. For the second row we replaced `dual.yaml` with `single.yaml` and used fresh output directories. Each row uses one synthetic exposure of the same particles. A maximum one-to-one assignment in XY with a four-pixel gate (26 µm) matched 57 of 60 labeled centers in both modes. The errors cover those 57 matches only.

| View | Detections | Unmatched detections | Mean absolute depth error | Mean absolute diameter error |
| --- | ---: | ---: | ---: | ---: |
| Dual phase retrieval | 65 | 8 | 5.41 µm | 0.16 µm |
| Single Gabor | 103 | 46 | 11.74 µm | 0.23 µm |

One frame cannot establish temporal identity or collision accuracy. In particular, the additional single-camera detections could create spurious tracks in a recording.

## Set the optics for a sequence

Edit the [HoloD3 acquisition file](../examples/holod3-acquisition.yaml). Use µm throughout. A factor of 1,000 in wavelength or distance changes the propagation itself.

| Setting | What to measure | What to check |
| --- | --- | --- |
| `wavelength_um` | Wavelength in the propagation medium | 532 nm is 0.532 µm. |
| `pixel_pitch_um` | Effective pitch at the particles, including magnification, binning and resizing | The HoloD3 grid uses the same pitch on both axes. |
| `image_size_px` | Array after registration and transforms | Use a side length or `[width, height]`. Both cameras must cover the same grid. |
| `reconstruction_start_um` | Propagation distance to slice 1 | Report event depth from a separately chosen physical datum. |
| `slice_count`, `slice_spacing_um` | Number of planes and distance between adjacent planes | Last plane = first plane + (count − 1) × spacing. |
| `phase_retrieval_distance_um` | Distance between the two propagation planes | Check camera order and registration. |
| `minip_slice_step` | Interval in slice indices used for the minimum intensity projection | The projected spacing is this value times `slice_spacing_um`. |

With the pinned revision, `--phase-overlap` selects the scaled search off the reference grid. To compare two instruments with a common search algorithm, use **`--phase-overlap-scaled` on both**. Without a supplied projection this selects direct MinIP reconstruction on both grids. Automatic selection can otherwise fall back to a different measurement model. The scaled estimator is experimental.

For example, after setting up an acquisition called `my-camera.yaml`, use the following commands with a local v6 model directory. Replace 74,900 µm and 4,000 frames/s with the event origin and rate of the recording.

```bash
H=data/upstream/holod3
ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
  --acquisition my-camera.yaml --phase-overlap-scaled --device cuda:0 \
  --output runs/42/measurement
ra3d link --particles runs/42/measurement --estimates rim --depth-repair split \
  --compact --output runs/42/link
ra3d normalize-tracks --link-run runs/42/link --event-origin-um 74900 \
  --fps 4000 --output runs/42/normalized
ra3d infer-combined --link-run runs/42/normalized --event-origin-um 74900 \
  --models models --scene-id 42 --output runs/42/combined
```

For a faster review list you can [run ranked triplets](physical-tracks.md#try-a-complete-example) on the same normalized observations. Keep the original HoloD3 output and link directory to trace an event back to the measurements.

## Where the model uses wavelength

HoloD3 propagates the optical field with the acquisition parameters. Its [scaled search](https://github.com/dainakai/HoloD3/blob/06da6e5b8734916fa1de33aa7973030c49e1679a/holod3/phase_grid.py) uses the paraxial ratio of wavelength times distance to pitch squared. With pitch *p* and wavelength *λ* in µm, the model's nominal depth step is `100 × (p / 10)² × (0.6328 / λ)` µm. For the rectangular example this is 50.26 µm, while the acquisition defines 60 µm between slices. HoloD3 maps its refined estimates back to the acquisition. Check `phase_scaling`, `optics`, the projection method and model fingerprints in `pipeline_summary.json`.

RA3D reads `rim_z_um` relative to the first plane and `rim_diameter_um` as a physical diameter. It adds the first-plane distance and subtracts the event origin when normalizing. Applying the wavelength ratio again here would distort the result. Check [physical input conversion](physical-tracks.md#how-the-conversion-works) and the [fixed-observation test](physical-tracks.md#check-the-effect-of-changing-coordinates) before interpreting differences in detection counts.

Optical scaling cannot restore particles lost through insufficient field coverage, defocus or occlusion. For a new instrument, check both particle recovery and the fraction of correctly linked pairs across a fixed time interval. Compare [collision matches at equal review effort](choose-detector.md) on independent labeled recordings. For unequal depth ranges, report the shared interval and the complete volume separately.
