# How do new HoloD3 measurements affect collision detection?

For the same 10,000 reviews, the [v6 delayed observation detector](triplet-delays.md) located **7,839 contacts** within the strict 3D tolerances using published tracks, **9,176** after updating HoloD3 and the linker, and **9,585** after also moving the reconstruction interval to cover the simulated volume.

These are development results on five synthetic scenes, each with 6,000 paired frames and 2,000 prescribed mergers. The detector learned from the other four scenes using [calibrated phase-overlap HoloD3 measurements](tracking-results.md). We held the fitted weights fixed within each comparison and supplied the actual first plane for each test input. This measures sensitivity to the input pipeline. The calibrated measurements also resemble the training inputs most closely.

Projected matching allows five frames and 350 µm in XY. Strict 3D matching allows two frames, 100 µm in XY and 500 µm in Z. Each comparison allows only one match per proposed event and per prescribed merger.

## Compare the same v6 model on three inputs

Each row uses the same [velocity correction](velocity-blend.md) and scores every recording with a model trained without it. We pooled the resulting lists and took the top 10,000 scores. No score tie crossed the review limit.

| Linked tracks | First plane | Projected AP | Strict 3D AP | Projected matches in 10,000 reviews | Strict matches in 10,000 reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | 64,900 µm | 0.91225 | 0.79714 | 8,484 | 7,839 |
| Updated, historical interval | 64,900 µm | 0.96881 | 0.91784 | 9,478 | 9,176 |
| Updated, calibrated interval | 74,900 µm | 0.98527 | 0.96817 | 9,678 | 9,585 |

**Which improvement depends on depth coverage?** At a fixed score cutoff of 0.5, we separated matches by the true contact depth. The original reconstruction interval ended 92,300 µm behind the front of the simulated volume. Of the 10,000 contacts, 465 lay farther away. Each row below has its own review count.

| Linked tracks | Reviews at 0.5 | Strict matches in the shared interval, out of 9,535 | Strict matches beyond the historical interval, out of 465 |
| --- | ---: | ---: | ---: |
| Published | 9,474 | 7,697 | 18 |
| Updated, historical interval | 9,477 | 9,052 | 24 |
| Updated, calibrated interval | 9,749 | 9,066 | 452 |

At the historical first plane the updated pipeline gained 1,454 strict matches and lost 99 in the shared interval. This change includes reconstruction, particle measurement, correction and linking. Moving the first plane then gained 429 matches and lost one in the far region. The effect in the shared interval was smaller, with 156 gains and 142 losses. Measure the depth origin and select a range that covers your own experiment.

The [v6 results](triplet-delay-inputs.json) include the counts at 9,000 reviews, score cutoffs, matches gained and lost, identity checks, and hashes of all 15 prediction tables. For the effect of **retraining** on different inputs, see [v2](#change-the-training-measurements-too) and [v4](#how-do-the-measurements-affect-learned-offsets).

Adding the [optional onset classifier](triplet-onset.md#accuracy-and-cost) gave 7,844, 9,185 and 9,592 strict matches in 10,000 reviews on the published, updated historical and updated calibrated tracks, respectively. The comparison script accepts `--onset-model` with a training directory containing the corresponding fold models.

For a narrower comparison, [change only the depth and diameter columns and the splitting policy](tracking-results.md#how-do-correction-and-splitting-affect-ranked-triplets) on identical HoloD3 detections. Those runs also use onset correction and duplicate ranking.

## Hold the collision detector fixed

The next two tables use the earlier [v2 motion verifier](triplet-motion.md), trained on calibrated measurements. At 90% projected recall, the three pipelines needed different score cutoffs.

| Raw tracks fed to the verified triplet model | First plane | Projected AP | Strict 3D AP | Reviews for 9,000 projected matches |
| --- | ---: | ---: | ---: | ---: |
| Published | 64,900 µm | 0.89777 | 0.74067 | 13,431 |
| Updated HoloD3 and Linker, historical interval | 64,900 µm | 0.96413 | 0.90139 | 9,074 |
| Updated HoloD3 and Linker, calibrated interval | 74,900 µm | 0.98219 | 0.95126 | 9,023 |

Projected AP improved in both steps on every recording. The first step changes reconstruction, particle estimation, correction and linking together. The second changes the first reconstruction plane and repeats those steps. The [three-way particle audit](tracking-results.md#compare-all-three-runs-on-identical-observations) gives the depth and diameter errors for observations common to all methods. Collision metrics instead count all 10,000 prescribed events, including those without a usable track.

## Which events changed at one cutoff?

The following counts use `score ≥ 0.5` for every model and input. This fixed comparison point is independent of the review counts above. Each criterion gets its own one-to-one matching over the **entire recording**. We then assign the matched truth events to depth ranges using the true contact location.

| Test measurements | Reviews | Projected matches | Unmatched in projection | Strict matches in the shared interval, out of 9,535 | Strict matches beyond the historical interval, out of 465 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | 7,755 | 7,248 | 507 | 6,703 | 18 |
| Updated, historical interval | 9,212 | 9,103 | 109 | 8,848 | 24 |
| Updated, calibrated interval | 9,507 | 9,405 | 102 | 8,843 | 449 |

The historical interval ended 167,200 µm from the camera, or 92,300 µm behind the volume front. With that interval unchanged, the updated pipeline matched 2,248 additional contacts in the shared region under the strict criterion and lost 103, a net gain of **2,145**. Moving the first plane then added 426 strict matches beyond the historical interval and lost one, a net gain of **425**. Inside the shared interval, 8,631 remained matched, 212 became matched and 217 were lost. For real holograms, measure the acquisition geometry independently and cover the depth where collisions can occur.

The [identity audit](triplets.md#which-particles-were-involved) verified both parents and the child for 6,202, 8,447 and 8,716 of the projected matches respectively. Event matching uses time and position only. A missing identity mapping can prevent verification even for a correctly located event.

## Change the training measurements too

Each cell gives projected AP followed by strict 3D AP. A row holds the source of the training tracks fixed. A column holds the test measurements fixed. The diagonal shows a detector trained and evaluated on the same type of measurements, always excluding the evaluated recording.

| Training tracks | Published test tracks | Updated, historical interval | Updated, calibrated interval |
| --- | ---: | ---: | ---: |
| Published | 0.94865 / 0.82776 | 0.95831 / 0.89074 | 0.98097 / 0.93901 |
| Updated, historical interval | 0.86153 / 0.69930 | 0.95496 / 0.90686 | 0.98155 / 0.95245 |
| Updated, calibrated interval | 0.89777 / 0.74067 | 0.96413 / 0.90139 | 0.98219 / 0.95126 |

When each detector was trained on its own type of measurements, reaching 9,000 projected matches required **9,894 reviews** on published tracks, **9,087** on the updated historical interval and **9,023** on the calibrated interval. The corresponding strict 3D AP values were 0.82776, 0.90686 and 0.95126. The calibrated interval gave the highest projected and strict AP in every row. The small differences between the two updated fits on calibrated tracks are specific to this simulation.

The [numerical record](triplet-inputs.json) contains the per-scene results, input hashes, training and evaluation model hashes, candidate counts, fixed-cutoff matches and identity checks. These recordings informed model selection. They do not establish performance on independent experiments.

## How do the measurements affect learned offsets?

With [v4 contact correction](triplet-offsets.md), the same model trained on the calibrated interval reached 9,000 projected matches after **12,603 reviews** on published tracks, **9,042** with the updated pipeline at the same first plane and **9,013** with the calibrated interval. We repeated the full comparison above with measurement augmentation and five fitted correction models. Each cell gives projected AP followed by strict 3D AP.

| Training tracks | Published test tracks | Updated, historical interval | Updated, calibrated interval |
| --- | ---: | ---: | ---: |
| Published | 0.95475 / 0.88352 | 0.96270 / 0.91601 | 0.98423 / 0.95862 |
| Updated, historical interval | 0.87192 / 0.62014 | 0.95844 / 0.92775 | 0.98471 / 0.96706 |
| Updated, calibrated interval | 0.91064 / 0.79501 | 0.96768 / 0.91619 | 0.98455 / 0.96616 |

At a fixed score cutoff of 0.5, the calibrated fit returned 9,446, 9,447 and 9,710 proposals on the three inputs. The corresponding strict matches were 7,676, 9,032 and 9,485 out of 10,000. Of the 9,535 mergers in the shared interval, it found 7,658, 9,008 and 9,032. Beyond that interval it found 18, 24 and 453 out of 465. Moving the first plane recovered 430 strict matches in the far region and lost one.

**Use the diagonal when refitting for each pipeline.** The corresponding review counts at 9,000 projected matches were 9,547, 9,052 and 9,013. The fit trained on updated tracks at the historical first plane also transferred well to the calibrated inputs. When we kept that fit and supplied the published tracks instead, strict AP fell from 0.92775 to 0.62014 even though the first plane was the same. Check the particle measurements and linking as well as the depth origin before deploying across pipelines.

The [v4 record](triplet-offset-inputs.json) contains all 45 prediction table hashes, model hashes, per-recording scores, parent and child identity checks, and gained and lost matches by depth. The five scenes are the same development recordings used to design the model.

## Reproduce the comparison

1. Complete the [three-way measurement audit](tracking-results.md#compare-all-three-runs-on-identical-observations). Keep each raw `link/trajectory3d.parquet` and its original frame numbers. Download the published training tracks and particle and collision labels as described in the [data guide](../README.md).
2. Run the following commands in Bash from the repository root with fresh output directories.

```bash
set -e
python examples/prepare_triplet_inputs.py --data data --control runs/control \
  --aligned runs/aligned --audits runs/three --output runs/triplet-inputs

ra3d train-triplets --project runs/triplet-inputs/aligned.yaml \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --verify-delays --save-fold-models --cpu-threads 8 --output models/delayed-inputs/aligned

python examples/compare_triplet_inputs.py --projects runs/triplet-inputs \
  --models models/delayed-inputs --trained-on aligned --blend-velocity \
  --tree-device native --threshold 0.5 --review-budget 9000 10000 \
  --cpu-threads 4 --output runs/delayed-inputs
```

The v6 command uses the [optional CPU extension](performance.md#speed-up-inference-on-a-cpu). Omit `--tree-device native` for the portable implementation. To repeat the v2 training and testing matrix, reuse the three projects created above.

```bash
for source in published control aligned
do
  first=64900
  if [ "$source" = aligned ]; then first=74900; fi
  ra3d train-triplets --project "runs/triplet-inputs/$source.yaml" \
    --measurement-first-plane-um "$first" --event-origin-um 74900 \
    --verify-motion --save-fold-models --cpu-threads 4 \
    --output "models/inputs/$source"
done

python examples/compare_triplet_inputs.py --projects runs/triplet-inputs \
  --models models/inputs --threshold 0.5 --cpu-threads 4 --output runs/input-comparison
```

For v4, keep the three prepared projects. Replace `--verify-motion` with `--learn-offsets`, change both occurrences of `models/inputs` to `models/offset-inputs`, and use `--output runs/offset-input-comparison` for the last command.

The [preparation script](../examples/prepare_triplet_inputs.py) checks all three trajectory hashes against the full-scene audit. It recreates the observation-to-particle mapping for each arm with the same eight-pixel XY gate and assignment rule. The original release mapping can differ. No smoothed tracks are needed.

The [comparison script](../examples/compare_triplet_inputs.py) uses the [saved fold models](triplet-motion.md#reuse-a-fold-on-another-measurement-of-the-same-scene) and checks the training scene lists at both stages. It verifies that scoring the original input reproduces the saved validation table. With `--blend-velocity`, only `x_um`, `y_um` and `offset_xy_weight` may differ. The script checks the original metrics separately and writes them to `unadjusted_validation`. The output contains one prediction table per model, measurement and recording and a pooled `summary.json`. To run just one row of a matrix, train only that model and specify its name with `--trained-on`. All three input projects are still required.
