# Check the depth origin before transferring a collision model

**Check which first plane was used when the coordinate model was fitted.** The published 3D model learned from trajectories reconstructed starting at 64,900 µm. The updated HoloD3 example starts at 74,900 µm to cover the simulated volume. Applying the old model to the latter tracks produced a depth bias close to −10 mm even when time and XY were accurate. The usual projected-XY event score cannot reveal this problem.

For the supplied **v6 track models**, [normalize external measurements before smoothing](physical-tracks.md). A [controlled comparison](physical-tracks.md#check-the-effect-of-changing-coordinates) quantifies what changes when the same particle positions are expressed on another grid.

## Decide whether to shift the output

| Case | Action |
| --- | --- |
| Reproducing the paper, or using the same plane as during fitting | Keep the original event depths. |
| Using a detector refitted on the 74,900 µm tracks with the same setup | Keep its fitted estimates. The new regressors have learned that geometry. |
| Using a frozen 64,900 µm model on the 74,900 µm tracks, with unchanged 100 µm spacing and event-truth origin | After any optional reranking, add 10,000 µm once to the corrected event depths. Verify on representative labeled data. |
| Different spacing, detector geometry, event-truth origin or depth-dependent distortion | Calibrate the coordinate system and [refit on matched observations](phase-training.md). A first-plane translation alone cannot account for those changes. |

The [HoloD3 adapter](upstream.md#compare-particle-and-track-accuracy) preserves fractional slices. At slice `s` with spacing `d`, the absolute camera distance is `first + (s − 1) × d`. The uncorrected event geometry instead uses `s × d`. A fixed physical point therefore moves by −10,000 µm in raw event coordinates when the first plane increases by 10,000 µm. The original coordinate regressors can retain their learned offset to event truth. The conversion below uses only acquisition settings. It estimates no parameters from evaluation labels.

## Export in the original event-truth coordinate system

Set the two numbers from the model's training configuration and the measurement's `optics.reconstruction_start_um`. The following values are specific to the synthetic comparison. Use one completed prediction table and a fresh output path.

```bash
ra3d align-depth --predictions runs/42/refined/predictions.parquet \
  --model-first-plane-um 64900 --measurement-first-plane-um 74900 \
  --output runs/42/events-aligned.parquet
```

The [conversion](../src/ra3d/event_depth.py) adds `measurement_first_plane_um − model_first_plane_um` to `z_um` and, when present, `z_um_before_refinement`. It stores the incoming values in `model_z_um` and `model_z_um_before_refinement`, plus the two plane positions and `depth_shift_um`. Scores, review order, frame, XY, raw keys and `z_um_raw` stay fixed. Keep the original outputs for any later model computation. The command refuses a second conversion and the reranker rejects already aligned input.

The output uses the origin of the training event labels. For the simulation, this is depth from the volume front. To compute a particle's absolute camera distance from its measured slice, use the [optical formula](custom-data.md) directly.

If you have both raw trajectories and refined events, you can then [re-estimate positions from the incoming and outgoing paths](event-projection.md#update-a-saved-prediction-table). Use the aligned table as input. This separate step converts raw slice fits into the event coordinates and keeps the aligned depth wherever the paths disagree.

## Check the result against event truth

```bash
python examples/audit_event_depth.py \
  --scene 42 runs/42/events-aligned.parquet runs/42/collision_events.parquet \
  --target-recall 0.90 --output runs/42/depth-audit.json
```

Repeat `--scene ID ALIGNED TRUTH` to pool scenes. Supply exhaustive event truth with `frame`, `x_um`, `y_um` and `z_um` in the target convention. The [audit](../examples/audit_event_depth.py) computes signed and absolute depth errors on the same one-to-one projected matches before and after conversion. When the requested recall is unattainable, these summaries are null and AP is still reported.

## What changed on five synthetic development scenes

These are **transfer diagnostics on the original training scenes**, with the collision models frozen. They describe sensitivity to the measurement pipeline. They do not estimate accuracy on unseen acquisitions. We measured the same 30,000 pairs with the updated HoloD3 model at each first plane, linked and smoothed each result, and reused the same collision weights. All four fitted methods originally used measurements from scenes 260740–260744. Each column includes all 10,000 prescribed events.

| Frozen model | XY AP at 64,900 | XY AP at 74,900 | Strict AP at 64,900 | Strict AP at 74,900 before shift | Strict AP at 74,900 after shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Image cascade | 0.91782 | 0.92352 | 0.66082 | 0.0000003 | 0.69251 |
| Image cascade and motion v1 | 0.93071 | 0.93733 | 0.65980 | 0.0000003 | 0.69127 |
| Image cascade and motion v2 | 0.95340 | 0.95640 | 0.73828 | 0.0000011 | 0.77793 |
| Trajectory v1 | 0.92093 | 0.92682 | 0.62625 | 0.0000004 | 0.66052 |

Projected AP allows ±5 frames and 350 µm in XY. Strict AP allows ±2 frames, 100 µm in XY and 500 µm in depth. All distances are in µm. A constant depth shift has no effect on projected AP. The two first-plane runs also cover different portions of the particle volume, so the difference between their XY scores includes coverage and tracking changes.

**Median absolute depth error in µm** uses the 9,000 one-to-one projected matches at each model's first threshold attaining 90% recall. The selected events can differ between models and acquisitions. Before and after the shift at 74,900 µm each row uses identical assignments.

| Frozen model | At 64,900 | At 74,900 before shift | At 74,900 after shift |
| --- | ---: | ---: | ---: |
| Image cascade | 56.00 | 9,950.78 | 53.31 |
| Image cascade and motion v1 | 56.03 | 9,950.66 | 53.31 |
| Image cascade and motion v2 | 26.80 | 9,977.46 | 25.32 |
| Trajectory v1 | 48.45 | 9,960.86 | 45.13 |

For motion v2 we exported and reread all 134,908 proposals using the CLI. Every score, ID, frame, XY estimate and raw coordinate was identical. The median signed depth error among the 9,000 projected matches moved from −9,977.42 µm to +22.58 µm. This is a change of reference, separate from improvements in particle measurement or event ranking.

### Reproduce the comparison

1. Use the [two reconstruction ranges](tracking-results.md) with the same phase weights and raw images. Keep detection and collision-image configurations separate. Set the same first plane within each pair of configurations. For collision images use 12 retrieval iterations and 2,048-pixel padding.
2. Use the published image cascade and fit [motion v1](performance.md#train-and-use-the-optional-model), [motion v2](image-context.md) and [trajectory v1](trajectory-only.md) from released development inputs. Keep every weight fixed for both runs.
3. Run `infer` with the two track tables and the image acquisition. Use `rerank` separately on the original image output for each motion model. Use `infer-tracks` for the trajectory model. For 74,900 µm data, convert each final prediction table with the command above. A zero shift on the historical tables can supply the same audit columns.
4. Run the audit across all five scenes for each model and first plane. Check the [full results and input hashes](depth-transfer.json) and [particle-level comparison](tracking-results.md) separately.
