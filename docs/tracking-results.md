# HoloD3 measurement and tracking results

For the corresponding test on the released terminal images, see [the three measurement settings on 260745](validation-inputs.md). This page covers the development recordings only.

The five development scenes contain 30,000 paired frames and 6,000,000 in-volume particle observations. We compared the published raw trajectories with a fresh run of [HoloD3](https://github.com/dainakai/HoloD3/tree/f5d48dc3ef457b28c0d4bcca1442203bdc337b45) and [HoloD3-Linker](https://github.com/dainakai/HoloD3-Linker/tree/633c18204ffd41b368379568072a0c4f363a791f). The new run improved depth estimates substantially. Its effect on identity retention was larger across 100 frames than between neighboring frames.

These results apply to the synthetic development scenes 260740–260744. The [held-out collision study](performance.md) uses different input measurements. Particle localization and identity retention provide separate diagnostics from collision AP.

For the effect on collision estimates, see [what happens when a fixed collision model receives tracks from a different first plane](depth-alignment.md).

[Compare collision detections on all three sets of measurements](triplet-inputs.md) to see how much of the gain comes from covering the far end of the volume.

## Compare the optical ranges first

Both pipelines used the same holograms, 10 µm pixel pitch and 1,024 planes at 100 µm spacing. For the updated run we set the first plane to the simulated volume front at 74,900 µm. The published first plane was 64,900 µm. We used YOLO, three phase-retrieval iterations, 1,536 px padding, the 56-tap interpolated projection, rim-corrected positions and diameters, and split repair. All five HoloD3 logs reported `interpolated_56` without fallback.

The observation set for each row consists of the **same truth particles matched by both methods** in the corresponding region. We used independent one-to-one XY assignments in each frame within eight pixels. Neither measured depth nor diameter influenced the assignment. Each error is the mean absolute difference in µm.

| Matched support | Observations | Published depth | New depth | Published diameter | New diameter |
| --- | ---: | ---: | ---: | ---: | ---: |
| All common observations | 5,800,551 | 1,237.97 | 124.51 | 5.64 | 1.62 |
| Inside both depth ranges | 5,352,364 | 374.73 | 119.11 | 3.13 | 1.65 |
| Outside the historical range | 448,187 | 11,546.95 | 189.03 | 35.61 | 1.27 |

The historical reconstruction ends at 167,200 µm. Particles farther from the camera account for 7.73% of the shared observations and 78.82% of the reduction in total absolute depth error. The second row is more informative when both reconstructions already span a particle's true position. It still reflects changes in the particle estimators and the reconstruction origin. For a real experiment, calibrate the first plane independently. Copying the simulation origin into a different apparatus can introduce a systematic offset.

## What changes if the first plane stays fixed?

A second HoloD3 run used the historical first plane of **64,900 µm** for all five scenes. This keeps the optical interval fixed when comparing the released pipeline with the updated particle estimates, linking and split repair. It does not isolate the effect of a single network. We used the same one-to-one XY assignment rule and the same 30,000 image pairs as above.

| Common observations at the historical first plane | Count | Published depth | New depth | Published diameter | New diameter |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 5,761,448 | 1,120.40 | 600.51 | 5.49 | 5.37 |
| Inside the reconstruction interval | 5,326,987 | 338.80 | 97.99 | 3.03 | 1.59 |
| Outside the reconstruction interval | 434,461 | 10,703.75 | 6,761.91 | 35.64 | 51.81 |

All four error columns are mean absolute errors in µm. Within the measured interval both depth and diameter improved. Beyond its far end, the updated diameter error **increased**. Calibrate the reconstruction interval to cover the volume of interest before relying on size estimates.

The updated run matched 5,792,148 of 6,000,000 particle observations. The common set here is smaller than the one in the preceding table, so subtracting values across those tables would mix a change of depth range with a change of matched particles. For identity retention, both comparisons use the same 2,806,676 possible pairs at a separation of 100 frames. At the historical origin the updated run retained 2,539,537 (90.482%) against 2,523,257 (89.902%) for the published tracks.

The [same-origin record](tracking-same-origin.json) contains the per-scene hashes and the pooled counts. To reproduce it, repeat the [audit](upstream.md#compare-particle-and-track-accuracy) and aggregation with `optics.reconstruction_start_um` set to `64900` for all new runs. Keep the simulated volume front at 74,900 µm and start in fresh directories.

### Compare all three runs on identical observations

The [three-way record](tracking-three-way.json) separates the change of measurement method from the change of depth range. Every entry is a mean absolute error in µm. Both updated runs use the same phase, rim correction and split-repair settings.

| Particle observations | Count | Published depth | Control depth | Aligned depth | Published diameter | Control diameter | Aligned diameter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All three methods | 5,761,374 | 1,120.33 | 600.44 | 100.07 | 5.49 | 5.37 | 1.55 |
| Inside both intervals | 5,326,914 | 338.73 | 97.92 | 100.72 | 3.03 | 1.59 | 1.59 |
| Beyond the historical interval | 434,460 | 10,703.58 | 6,761.92 | 92.11 | 35.64 | 51.81 | 1.17 |

Inside both reconstruction intervals, switching to the updated measurement and linking method reduced depth error from 338.73 to 97.92 µm. Moving the first plane from 64,900 to 74,900 µm then slightly increased error to 100.72 µm on that same subset. The large overall gain from moving the first plane came from covering the far end of the simulated volume, where depth error fell from 6,761.92 to 92.11 µm. These are conditional errors for matched observations. They exclude particles missed by any method.

A three-way comparison counts a particle only when all three pipelines match it to the same simulated identity and frame. Each pipeline still performs its own assignment in XY. Begin with the historical HoloD3 control and the aligned run in separate trees, here `runs/control` and `runs/aligned`. Audit the control first. Then supply its audit and linked table alongside the aligned run.

```bash
for scene in 260740 260741 260742 260743 260744
do
  python examples/audit_tracking.py --data data --scene "$scene" \
    --run "runs/aligned/$scene/phase" --link "runs/aligned/$scene/link" \
    --control-audit "runs/control/$scene/audit/tracking.json" \
    --control-tracks "runs/control/$scene/link/trajectory3d.parquet" \
    --output "runs/three/$scene" || exit 1
done
python examples/summarize_tracking.py runs/three/26074[0-4]/tracking.json \
  --output runs/three/pooled.json
```

The script checks the scene, truth and track hashes, frame span, XY gate, calibration, recorded detector settings and linking options. The report keys `frozen`, `control` and `phase` refer to the published tracks, the updated run at 64,900 µm and the updated run at 74,900 µm. The common set limits paired errors only. The exported mapping still covers every aligned match for training. Keep the event labels separate.

## How long does an identity persist?

The following table returns to the updated run with a first plane of 74,900 µm. For each time separation we enumerated pairs of observations with the same simulated particle ID. A pair succeeds when both endpoints are detected and mapped to the same linked track. Missed observations count against recall. The number of possible pairs decreases with separation as particles enter, leave or coalesce.

| Separation | Truth pairs | Published correct | Updated correct | Published recall | Updated recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 frame | 5,957,962 | 5,593,102 | 5,595,442 | 93.876% | 93.915% |
| 10 frames | 5,586,255 | 5,138,720 | 5,144,211 | 91.989% | 92.087% |
| 30 frames | 4,794,047 | 4,376,705 | 4,387,059 | 91.295% | 91.511% |
| 100 frames | 2,806,676 | 2,523,257 | 2,540,446 | 89.902% | 90.514% |

Detection coverage was nearly identical. Of 6,000,000 truth observations, the two methods matched 5,800,676 and 5,800,677 respectively. The 100-frame gain ranged from 0.45 to 1.04 percentage points across the five scenes. Restricting to pairs where both endpoints were matched in both pipelines, identity retention over 100 frames rose from 94.73% to 95.38%. Matching endpoints can miss an intermediate identity swap or a gap. Pairs sharing observations are statistically dependent.

We also repeated the assignment on scene 260740 at four and twelve pixels. The 100-frame recall gains were 0.45 and 0.46 percentage points respectively, compared with 0.46 at eight pixels. This check probes sensitivity to the choice of assignment radius. It cannot rule out projection ambiguities.

## Separate measurement correction from track splitting

On development scene 260740 we kept the detector table and the 74,900 µm first plane fixed. We changed which depth and diameter columns entered the linker and whether it split tracks with persistent depth discontinuities. The same frozen [trajectory model](trajectory-only.md) then scored all four conditions. The underlying model was trained on the released versions of these development scenes, so the last column is a **training-scene diagnostic**.

| Measurement columns | Depth repair | Track IDs | Diameter MAE (µm) | 100-frame recall | Collision AP |
| --- | --- | ---: | ---: | ---: | ---: |
| Refined, before rim correction | Off | 19,647 | 1.755 | 90.663% | 0.92145 |
| Refined, before rim correction | Split | 19,901 | 1.755 | 90.634% | 0.92944 |
| Rim-corrected | Off | 19,646 | 1.632 | 90.647% | 0.92134 |
| Rim-corrected | Split | 19,902 | 1.632 | 90.614% | 0.92840 |

The diameter improvement from rim correction did not increase collision AP in this particular scene. Splitting raised collision AP with both sets of estimates even though slightly fewer long-lag pairs retained an ID. A split creates new track endings and changes which encounters enter the detector. Evaluate these choices with event labels from independent scenes before deploying them.

## How do correction and splitting affect ranked triplets?

With split repair enabled, using both rim corrections recovered **51 more mergers in 10,000 reviews**. With rim corrections enabled, turning on splitting recovered **six more**. The small reduction in long-term identity retention after splitting therefore does not tell us how many mergers a reviewer will find.

We used the same HoloD3 particle detections and 74,900 µm first plane in all four conditions. Here `original` means the refined estimates from this phase-overlap run, before rim correction. For each of the five development recordings, we fitted the v6 triplet and onset models on the other four recordings using rim correction and splitting. We kept those weights fixed across conditions and used velocity blending and [duplicate ranking](triplet-duplicates.md) throughout. This comparison measures sensitivity to changes in the input of that fitted detector. The single-recording trajectory diagnostic above uses a different model and a wider, projected matching rule.

| Estimates | Repair | 100-frame recall | Proposals | Strict AP | Matches in 9,000 reviews | Matches in 10,000 | All three IDs verified in 10,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | `off` | 90.550% | 29,818 | 0.96728 | 8,951 | 9,563 | 8,816 |
| `original` | `split` | 90.517% | 29,747 | 0.96749 | 8,952 | 9,569 | 8,814 |
| `rim` | `off` | 90.546% | 26,592 | 0.96972 | 8,978 | 9,614 | 8,882 |
| `rim` | `split` | 90.514% | 26,565 | 0.97010 | 8,979 | 9,620 | 8,882 |

The four runs matched exactly the same **5,800,677 of 6,000,000** truth observations using the eight-pixel XY gate. Over that set, rim correction reduced diameter MAE from 1.746 to 1.622 µm and depth MAE from 125.79 to 124.60 µm. Splitting changed track IDs while preserving the measured positions and diameters. All recall values use 2,806,676 possible endpoint pairs.

The table pools 10,000 prescribed mergers across recordings. We accepted complete score groups and matched proposals one to one within two frames, 100 µm in XY and 500 µm in Z. We then [checked both parents and the child](triplets.md#which-particles-were-involved) for the matched events. For example, of 9,620 matches with both corrections and splitting, 8,882 had all three IDs verified, 444 lacked a complete mapping and 294 had at least one conflicting assignment.

With splitting enabled and a pooled budget of 10,000, **77** mergers entered the matched set after rim correction and **26** left it. With rim corrections enabled, splitting gained seven and lost one. When we instead allowed 2,000 reviews per recording, the gains from rim correction with splitting were 7, 8, 6, 16 and 10 in scene order. The two budgets allocate reviews differently. The [full results](link-settings.json) include both allocations, projected matching, input hashes and endpoint counts.

### Repeat the four triplet runs

Use the [v6 training setup](triplet-inputs.md#reproduce-the-comparison) and [onset training](triplet-onset.md#fit-with-omitted-recordings) with `--save-fold-models`. Start from the same calibrated phase-overlap output in each scene. Use fresh output directories and the raw linked tables.

```bash
for scene in 260740 260741 260742 260743 260744
do
  for estimate in original rim
  do
    for repair in off split
    do
      ra3d link --particles "runs/aligned/$scene/phase" \
        --estimates "$estimate" --depth-repair "$repair" \
        --output "runs/links/$scene/$estimate-$repair" || exit 1
    done
  done
done
```

Run this Python example from the same directory to reproduce strict AP and both pooled review counts. The saved folds exclude the recording being scored. Replace the optical settings only when adapting the protocol to another experiment.

```python
from pathlib import Path
import json

from ra3d.config import DEVELOPMENT_SEEDS, Units
from ra3d.event_projection import DepthCalibration
from ra3d.io import read_table
from ra3d.rerank import development_metrics
from ra3d.tracks import read_tracks
from ra3d.triplet_model import TripletDetector

fit = Path("models/delayed-inputs/aligned")
onset = Path("models/onset/folds")
manifest = json.loads((fit / "triplets.json").read_text())
truth = {}
predictions = {k: {} for k in ("original-off", "original-split", "rim-off", "rim-split")}
for scene in DEVELOPMENT_SEEDS:
    detector = TripletDetector.from_fold(fit, scene, manifest, onset_model=onset / f"scene{scene}")
    truth[scene] = read_table(f"data/labels/train/seed{scene}/collision_events.parquet")
    for name, tables in predictions.items():
        path = Path(f"runs/links/{scene}/{name}/trajectory3d.parquet")
        tables[scene], _ = detector.predict(
            read_tracks(path),
            scene_id=scene,
            calibration=DepthCalibration(74900, 74900),
            units=Units(),
            cpu_threads=4,
            tree_device="cpu",
            blend_velocity=True,
            downrank_duplicates=True,
        )

for name, tables in predictions.items():
    results = development_metrics(tables, truth, strict=True, review_budgets=[9000, 10000])
    counts = [row["matched_events"] for row in results["review_budgets"]["strict_3d"]]
    print(name, results["strict_3d"]["event_ap"], counts)
```

## Repeat the comparison

Follow the [raw-track audit](upstream.md#compare-particle-and-track-accuracy) for each development scene. Use separate directories and keep the calibration and options fixed. Then run the following from the RA3D source directory.

```bash
python examples/summarize_tracking.py runs/26074[0-4]/audit/tracking.json \
  --output runs/pooled-tracking.json
```

The [pooled results](tracking-comparison.json) include per-scene values and input hashes. Pooling sums counts before division and weights errors by the number of matched observations. The script rejects duplicate seeds and inconsistent optical or linking settings. The five scenes must be independent inputs. Keep alternate treatments of one scene in separate reports.

To reproduce the four-condition diagnostic, run the same `ra3d link` command on one phase-overlap table with each combination of `--estimates original` or `rim` and `--depth-repair off` or `split`. Run the raw-track audit, smooth each result with automatic parameter selection, and use that result's matching raw and smoothed tracks in `ra3d infer-tracks`. Evaluate with the released event table and the [projected-XY protocol](performance.md#evaluation-rules). Do not replace the linked inputs of an existing review workspace.
