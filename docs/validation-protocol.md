# Validate a detector on a new recording

Choose the detector, optical calibration, score cutoff and review limit before opening the event annotations. Run the detector once, save its predictions, then score those files. For our synthetic comparison the primary question is **how many distinct mergers the detector locates in 3D within a fixed number of reviews**. A second question is how many reviews a fixed score cutoff generates under a change in collision rate or particle density.

The [evaluation plan](validation-plan.json) records the choices frozen locally on 26 December 2026 at 14:53 JST. It includes the source revisions, weight hashes, input image digests, cutoffs and review limits. The registration checksum identifies the original local record, which also includes paths and implementation checksums. Model and image hashes identify the exact inputs used. To train a replacement model, use the [five development scenes](phase-training.md) and choose new cutoffs on development predictions.

Read the [collision results and timings](validation-results.md) and [measurement comparison](validation-inputs.md). The full tables cover each of the choices below, including coordinate checks and alternative cutoffs.

## Which data answer which question?

Every recording spans 6,000 synchronized image pairs at 4,000 frames/s. The synthetic generator prescribes mergers and disables additional natural coalescence. Half of the prescribed mergers use the empirical chase distribution and half use stratified pairs.

| Recording | Particles per frame | Prescribed mergers | Review limits | Purpose |
| --- | ---: | ---: | ---: | --- |
| 260745 | 200 | 2,000 | 1,800 and 2,000 | Reprocess the published terminal images with updated HoloD3 and compare three sets of tracks. Historical results are already known. |
| 260746 | 200 | 2,000 | 1,800 and 2,000 | Evaluate another simulated draw with the same high collision rate. |
| 260756 | 100 | 100 | 90 and 100 | Test transfer to the lower particle population. |
| 260749 | 200 | 100 | 90 and 100 | Change the collision rate at the original particle population. |
| 260753 | 300 | 100 | 90 and 100 | Test transfer to the higher particle population. |

We fitted the collision models on 260740–260744 only. The empty control 260747 and rare-event controls 260748, 260766 and 260751 supported development checks. Report each evaluation recording separately. Different population settings use different particles and backgrounds. These simulations cannot establish accuracy on laboratory images.

To regenerate 260746, use the [scene generator and renderer](simulation.md) with seed 260746. For the rare recordings also change `--target-planned-collisions` to 100, `--half-mixture-coverage-collisions` to 50 and `--target-particles` to the table value. The generator theme was `collision_benchmark_low_rate` for 260749 and `collision_benchmark_density` for the other two. Use the released PNG files for 260745. Rounding in the Python renderer can change pixel intensities relative to the published images.

At 100 particles per frame, the generator scheduled only 52 of the requested 100 mergers on the first evaluation draw, 260752. The predefined retry rule took the first complete schedule, advancing the seed by four and allowing up to six attempts. Seed 260756 succeeded on the second attempt. The other evaluation draws needed no retries. No detector results entered that choice. Requiring a complete schedule can still favor particular particle arrangements.

## Keep the coordinate systems consistent

Use [HoloD3 phase overlap and the pinned linker](upstream.md#install-the-two-environments). The detector uses YOLO, the 56-tap projection, three phase retrieval iterations and 1,536-pixel padding. Link with rim-corrected depth and diameter and split repair. Keep the raw linked observations for candidate geometry and the matching [automatically smoothed tracks](upstream.md#link-and-smooth) for trajectory features. Collision image crops use 12 iterations and 2,048-pixel padding.

The main first plane and simulated event origin are both 74,900 µm. For the original paper model and motion v1 trained at 64,900 µm, [translate the final event depths](depth-alignment.md) by +10,000 µm once, after ranking. Use `paper_aligned` for the main image comparison. The unshifted `paper` and `motion` entries diagnose the coordinate mismatch. Their scores, times and XY estimates are identical to the aligned versions. Do not apply that translation to a model fitted at the new first plane.

For 260745, also reconstruct the same images at the historical first plane of 64,900 µm. Run the same standalone detector on the published raw tracks, the updated tracks at 64,900 µm and the updated tracks at 74,900 µm. Give each run its actual `--measurement-first-plane-um` and the same `--event-origin-um 74900`. The first contrast includes measurement and linking changes. The second measures the effect of moving the reconstruction interval. Match contacts across the entire recording before separating those within and beyond the historical far limit of 92,300 µm in event coordinates.

## Reproduce the particle comparison on the released images

Run these commands from the checkout with HoloD3 and its phase weights installed. Download the released tracks and annotations first. The second command also downloads and extracts the 6,000 image pairs.

```bash
ra3d download --tier labels --tier tracking --scene 260745 --output data
ra3d download --tier holograms --scene 260745 --output data --extract
```

Create two HoloD3 configurations from the [acquisition template](../examples/holod3-acquisition.yaml). This keeps both measurement settings separate from the released collision-image configuration. Use a fresh output directory.

```bash
python - <<'PY'
from pathlib import Path
import yaml

images = Path("data/holograms/validation/seed260745").resolve(strict=True)
base = Path("runs/validation/260745")
base.mkdir(parents=True, exist_ok=False)
config = yaml.safe_load(Path("examples/holod3-acquisition.yaml").read_text())
config["name"] = "ra3d-260745"
for side in ("primary", "secondary"):
    config["frames"][side + "_holograms"] = str((images / side).resolve(strict=True))
for first in (64900, 74900):
    config["optics"]["reconstruction_start_um"] = float(first)
    (base / f"holod3-{first}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
```

Measure and link each set independently. For an image-based collision run, use the matching first plane in the RA3D acquisition file as well.

```bash
H=data/upstream/holod3
base=runs/validation/260745
for first in 64900 74900
do
  ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
    --acquisition "$base/holod3-$first.yaml" \
    --phase-overlap --limit 0 --device cuda:0 --output "$base/$first/phase" || exit 1
  ra3d link --particles "$base/$first/phase" --estimates rim --depth-repair split \
    --output "$base/$first/link" || exit 1
done
```

After saving all collision predictions, use `--published-validation` to audit 260745. The first command checks the updated historical interval against the public tracks. The second adds the updated 74,900 µm run and restricts the paired errors to truth observations matched in all three runs.

```bash
base=runs/validation/260745
python examples/audit_tracking.py --data data --published-validation \
  --run "$base/64900/phase" --link "$base/64900/link" --output "$base/control"
python examples/audit_tracking.py --data data --published-validation \
  --run "$base/74900/phase" --link "$base/74900/link" \
  --control-audit "$base/control/tracking.json" \
  --control-tracks "$base/64900/link/trajectory3d.parquet" --output "$base/three"
```

The audit uses a one-to-one XY assignment within eight pixels in each frame. Read the [tracking denominators](upstream.md#compare-particle-and-track-accuracy) before comparing identity retention at 1, 10, 30 or 100 frames. The validation mapping supports [identity checks](identity-review.md) only. Keep it out of training. The development summary script rejects this seed. For the four additional draws, use the [single-recording audit](upstream.md#check-one-labeled-recording).

## Compare the saved event tables

Use the model-specific cutoffs in `settings.high` or `settings.rare` in the [plan](validation-plan.json). They transfer development operating points unchanged to both matching rules. An absolute cutoff and a limit on reviews answer different questions. The larger review limit equals the number of prescribed mergers by design. For an experiment with an unknown count, set the limit from available review time.

| Key in the plan | How to produce the predictions |
| --- | --- |
| `trajectory`, `trajectory_reference` | [Trajectory v6 with XY projection](trajectory-only.md), with recording ranks or training ranks. The rare `trajectory_reference_secondary` uses the same predictions and the second development cutoff. |
| `v6_original` | [Delayed-child triplets](triplet-delays.md) without the later inference adjustments. |
| `onset_triplets`, `onset_ranked_triplets` | Triplets v6 with velocity blending and [onset correction](triplet-onset.md). Add [duplicate ranking](triplet-duplicates.md) for the primary standalone detector. |
| `onset_ordinary`, `onset_alternatives` | [Combine the two detectors](choose-detector.md#which-output-should-i-review) at base weight 0.2 using training ranks and triplets before duplicate ranking. The second run keeps both positions. |
| `onset_rescored_ranked`, `onset_rescored_alternatives` | Add the [proposal rescorer](triplet-rescorer.md) to the standalone ranking or the two-position combination. |
| `paper`, `motion` and their `_aligned` versions | [Released image cascade and motion v1](performance.md), with the first-plane conversion described above for the aligned pair. |
| `refit_image`, `refit_motion`, `refit_timing`, `refit_projected` | [Image cascade fitted on updated measurements](image-training.md), then separate motion and timing rerankers. The last run applies XY projection to the timing variant. |
| `triplets`, `velocity`, `lag2` | Rare-event controls using the earlier v4 ranking with v5 identity output, the same ranking with velocity blending, and the delayed-child verifier with velocity blending. The latter preserves the original probability-to-logit conversion before averaging. |
| `combined`, `half`, `half_reference` | [Earlier combinations](rare-collisions.md) with trajectory weight 1 or 0.5. The last uses training ranks. |
| `keep`, `keep_reference`, `lag2_reference` | Keep both positions at weight 0.2 with velocity blending and recording ranks, training ranks, or the delayed-child verifier with training ranks. |

There are 17 settings on each high-rate recording and 18 on each rare one. Some share weights or predictions. Use [the paired comparison command](choose-detector.md#which-mergers-did-the-new-model-find) with the reference first and the two budgets for that recording. Projected matching allows five frames and 350 µm in XY. Strict matching allows two frames, 100 µm in XY and 500 µm in Z. Both allow only one proposal per annotation and one annotation per proposal. Include complete score ties. Average precision uses the precision envelope across the full ranking.

Use `--localization` with the names in `localization_panels` to compare errors on [the same projected events](choose-detector.md#how-close-were-the-estimated-contacts). Check particle identities only after assigning events spatially. Report the best F1 and the first threshold reaching 90% recall as descriptions of a labeled curve. Selecting a deployment cutoff from either value on the evaluation recording would bias a test of transfer.
