# Synthetic scenes and hologram generation

RA3D includes the numerical scene generator and a Python/PyTorch angular-spectrum renderer. Generating labels is separate from rendering images, so you can study particle dynamics without producing thousands of holograms.

## Regenerate a paper scene

From the repository root:

```bash
python -m ra3d.simulation.generate \
  --project-root . --out-dir runs/synthetic-seed260740 \
  --theme collision_benchmark_260715_halfmix25_v1 \
  --frames 6000 --seed 260740 --target-particles 200 \
  --target-planned-collisions 2000 --half-mixture-25um \
  --half-mixture-coverage-collisions 1000 \
  --half-mixture-candidates-per-pair 6000 \
  --half-mixture-parent-lead-frames 1500 \
  --diameter-density-csv src/ra3d/config/simulation/diameter_distribution_260715.csv \
  --velocity-quantiles-csv src/ra3d/config/simulation/velocity_quantiles_260715.csv \
  --disable-natural-collisions --small-particle-y-jitter --refresh-source
```

Change only `--seed` to generate the other five paper scenes. The full seed260740 port was checked against the original: all 2,000 events, 200 initial particles, 2,102,484 per-frame particle records and 8,378 trajectory records matched at rtol 1e-10 / atol 1e-8, including matching categorical columns.

The generator samples diameters from the bundled experimental distribution, horizontal/axial velocities from the bundled inverse CDF, and vertical velocities from Beard terminal velocity minus 0.26 m/s upward flow. Small droplets receive the specified bounded per-particle vertical jitter. Particle replenishment and collision parents begin outside the padded propagation boundary. Coalescence conserves volume and momentum. Half the planned collisions follow the empirical chase distribution and half cover stratified 25 µm diameter pairs, speed tiers and impact-parameter tiers.

`labels/` contains complete particle/event truth. `metadata/` records parameters, sampled distributions, pair coverage and source snapshots. Use a fresh output directory for a changed recipe. Arbitrarily shortened scenes cannot necessarily accommodate 1,500-frame collision-parent lead times and 2,000 events; adjust planning parameters together for small custom simulations.

## Render synchronized images

```bash
python -m ra3d.simulation.render \
  --particles runs/synthetic-seed260740/labels/particles.csv \
  --output runs/synthetic-seed260740/holograms --device cuda:0 \
  --start-frame 0 --end-frame 6000 --resume
```

`--end-frame` is exclusive. Each frame produces `primary/000001.png` and `secondary/000001.png` for frame 0, and so on. `--resume` skips already present pairs. The renderer records optical settings in `render.json`.

The reference optical simulation uses a 1,536-pixel propagation plane with a 1,024-pixel central crop, 10 µm pixel pitch, 0.6328 µm wavelength and gray background 77.5. Opaque particle disks are ordered by depth; the wavefront propagates between particles before being observed at the two camera planes. This preserves multiple-particle transmission rather than summing independent particle images. `RenderOptions` provides explicit Python overrides for new optical experiments.

The Python renderer differs from the original Julia output by at most one gray level in the four verified reference images, due to floating-point/quantization details. Use the released original PNG shards for exact image replay. The generator is noise-free; performance on a new experimental imaging system requires separate validation.

The scene geometry Z origin used by the simulator is separate from the reconstruction-slice origin. Use the released acquisition YAML for the paper's reconstructed measurements; do not copy camera-front distances directly into collision-table `z_um`.

## Change the optics while keeping the same particle motion

Use [render_optical_sequence.py](../examples/render_optical_sequence.py) from a checkout with the full installation. It renders both cameras, writes the matching HoloD3 acquisition and records checksums. This small example needs no data downloads or fitted weights. It has 128 frames, two idealized mergers and a pair that crosses in projection. The child appears immediately at each merger.

```bash
python examples/make_triplet_demo.py --physical --delay 0 --output runs/motion
python examples/render_optical_sequence.py --particles runs/motion/tracks.csv \
  --output runs/reference
python examples/render_optical_sequence.py --particles runs/motion/tracks.csv \
  --pixel-pitch-um 12.8 --image-size-px 800 --fft-padding-side 1200 \
  --wavelength-um 0.532 --volume-front-um 54900 --reconstruction-start-um 52900 \
  --slice-count 523 --slice-spacing-um 200 --minip-slice-step 1 --output runs/changed
```

Each output directory must be new. For a quick file check add `--end-frame 1` to each render command. For larger runs add `--device cuda:0`. The example uses the same noise-free propagation code as the paper simulator. It accepts square images with even dimensions. The [measurement interface](optical-settings.md) also accepts rectangular images.

| Physical quantity | Reference | Changed |
| --- | ---: | ---: |
| Pitch × side in pixels | 10 µm × 1,024 | 12.8 µm × 800 |
| Active and padded field widths | 10.24 and 15.36 mm | 10.24 and 15.36 mm |
| Wavelength | 632.8 nm | 532 nm |
| Distance to the front of the particle volume | 74.9 mm | 54.9 mm |
| First reconstructed plane | 74.9 mm | 52.9 mm |
| Depth relative to the volume front | 0 to 102.3 mm | −2 to 102.4 mm |
| Projection plane spacing | 2 × 100 µm | 1 × 200 µm |

Check `render.json` in both directories. The input checksum, frame count and physical field widths should agree. The acquisition and PNG checksums should differ. Both cameras see the same lateral grid and default to a 21,450 µm separation. Changing the volume front moves both cameras. Changing only the reconstruction interval leaves the recorded field unchanged. To test a different slice range on existing images, copy `holod3.yaml` into a second file beside it, edit the reconstruction settings and measure into a new directory.

For each run, use its `holod3.yaml` with [scaled phase measurement](optical-settings.md#set-the-optics-for-a-sequence). Pass the **volume front** from `event_origin_um` in `render.json` to normalization and inference. In the changed run a particle 30.2 mm into the volume has an absolute depth of 85.1 mm and lies 32.2 mm past the first reconstructed plane. Its labeled event depth remains 30.2 mm.

For a larger scene point `--particles` at the generated `labels/particles.csv` or an equivalent Parquet file. Supply consecutive frames from zero, with at least one particle per frame. The script uses `frame`, `x_um`, `y_um`, `z_um` relative to the volume front and `diameter_um`. It converts X and Y to pixels at the requested pitch, ignores old pixel columns and keeps all supplied particles, including those outside the crop. Keep off-axis particles within the propagation field when preparing a scene. Select those with centers inside the observed volume separately when evaluating recovery.

This example deliberately changes several settings together. To isolate a wavelength effect, change only `--wavelength-um` in the reference command. For a pitch comparison, adjust the image and padding sides as well to preserve the two field widths. Comparing [different coordinate encodings of the same measurements](physical-tracks.md#check-the-effect-of-changing-coordinates) tests a separate question.

## Check both contacts from the rendered images

Install the [tracking and measurement environments](upstream.md#install-the-two-environments) and supply the [fitted model directories](combined.md#check-the-four-model-directories) before this step. Start with both complete 128-frame renders above. From the RA3D checkout, the following Bash loop remeasures each frame, assigns identities, checks them against the original particles and scores the linked observations. The detector receives only the normalized tracker output. The audit reads the labels separately.

```bash
H=data/upstream/holod3
for setup in reference changed
do
  D=runs/$setup
  front=74900
  if [ "$setup" = changed ]; then front=54900; fi
  ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
    --acquisition "$D/holod3.yaml" --phase-overlap-scaled --device cuda:0 --output "$D/phase"
  ra3d link --particles "$D/phase" --compact --physical-gates --estimates rim \
    --depth-repair split --output "$D/link"
  python examples/audit_linked_tracks.py --scene-id 0 --frames 128 --link-run "$D/link" \
    --particles runs/motion/tracks.csv --truth-id track_id --truth-xy-um --xy-gate-um 80 \
    --volume-front-um "$front" --output "$D/audit"
  ra3d normalize-tracks --link-run "$D/link" --event-origin-um "$front" \
    --fps 4000 --output "$D/normalized"
  ra3d infer-combined --link-run "$D/normalized" --event-origin-um "$front" \
    --models models --output "$D/combined"
done
```

Compare `combined/predictions.csv` with `runs/motion/truth.csv`. The two contacts occur at frames 36 and 92 at depths 30,200 and 70,200 µm. The crossing at frame 64 is separated in depth. Sort by `candidate_frame` to compare the same contacts across runs because the score order can change.

We ran this check with CPU rendering, HoloD3 `06da6e5` on CUDA, YOLO and direct MinIP, Linker `633c182`, and the v6 models fitted on scenes 260740–44. The table gives matched centers under the 80 µm XY gate, matched-particle mean absolute depth error and combined predictions in time order.

| Setup | Matched centers | Mean depth error | Linked tracks | Frame 36 depth | Frame 92 depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 468/472 | 15.14 µm | 6 | 30,201.7 µm | 70,203.5 µm |
| Changed | 467/472 | 19.20 µm | 6 | 30,198.4 µm | 70,190.3 µm |

In both cases the combined model returned two events, both on the labeled frames. This small example checks the measurement and coordinate conventions. It cannot estimate accuracy for a crowded field or a new instrument.

To compare the two lists without particle or collision labels, [pair contacts in the same coordinates](event-agreement.md#align-the-two-coordinate-systems). The two proposals change rank between these runs.

### Compare the same particles in both runs

Use the two audit directories and their matching raw linked tables. This step needs neither the holograms nor the collision models.

```bash
python examples/compare_tracking_audits.py --particles runs/motion/tracks.csv \
  --reference runs/reference/audit runs/reference/link/trajectory3d.parquet \
  --other runs/changed/audit runs/changed/link/trajectory3d.parquet \
  --lag 10 --output runs/paired-tracking.json
```

The example matched **467 of 472** observations in both runs. Among 382 pairs of observations separated by ten frames and detected in both runs, 379 retained one track ID at the reference settings and 380 at the changed settings. The runs agreed on all 379 reference successes. The [paired comparison guide](upstream.md#compare-two-tracking-runs-on-shared-particles) explains which pairs are eligible and how to read the errors.
