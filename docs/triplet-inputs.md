# How do new HoloD3 measurements affect collision detection?

For each recording we applied **the same fitted collision detector** to three sets of linked tracks from the same holograms. The updated measurements reduced the review list from **13,431 to 9,074** at 9,000 projected matches with the historical first plane. Extending the reconstruction range to the simulated volume front reduced the list to **9,023** and recovered many contacts near the far end of the volume.

These are development results on five synthetic scenes, each with 6,000 paired frames and 2,000 prescribed mergers. The detector learned from the other four scenes using [calibrated phase-overlap HoloD3 measurements](tracking-results.md). We held the fitted weights fixed within each comparison and supplied the actual first plane for each test input. This measures sensitivity to the input pipeline. The calibrated measurements also resemble the training inputs most closely.

## Hold the collision detector fixed

| Raw tracks fed to the verified triplet model | First plane | Projected AP | Strict 3D AP | Reviews for 9,000 projected matches |
| --- | ---: | ---: | ---: | ---: |
| Published | 64,900 µm | 0.89777 | 0.74067 | 13,431 |
| Updated HoloD3 and Linker, historical interval | 64,900 µm | 0.96413 | 0.90139 | 9,074 |
| Updated HoloD3 and Linker, calibrated interval | 74,900 µm | 0.98219 | 0.95126 | 9,023 |

Projected AP improved in both steps on every recording. The first step changes reconstruction, particle estimation, correction and linking together. The second changes the first reconstruction plane and repeats those steps. The [three-way particle audit](tracking-results.md#compare-all-three-runs-on-identical-observations) gives the depth and diameter errors for observations common to all methods. Collision metrics instead count all 10,000 prescribed events, including those without a usable track.

For projected matching we allow five frames and 350 µm in XY. Strict 3D matching allows two frames, 100 µm in XY and 500 µm in Z. The review counts use the first point to reach 90% projected recall on each pooled curve. They require different score cutoffs.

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

## Reproduce the comparison

1. Complete the [three-way measurement audit](tracking-results.md#compare-all-three-runs-on-identical-observations). Keep each raw `link/trajectory3d.parquet` and its original frame numbers. Download the published training tracks and particle and collision labels as described in the [data guide](../README.md).
2. Run the following commands in Bash from the repository root with fresh output directories.

```bash
set -e
python examples/prepare_triplet_inputs.py --data data --control runs/control \
  --aligned runs/aligned --audits runs/three --output runs/triplet-inputs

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

The [preparation script](../examples/prepare_triplet_inputs.py) checks all three trajectory hashes against the full-scene audit. It recreates the observation-to-particle mapping for each arm with the same eight-pixel XY gate and assignment rule. The original release mapping can differ. No smoothed tracks are needed.

The [comparison script](../examples/compare_triplet_inputs.py) uses the [saved fold models](triplet-motion.md#reuse-a-fold-on-another-measurement-of-the-same-scene) and checks the training scene lists at both stages. It verifies that scoring each original input reproduces its validation table exactly. The output contains one prediction table per model, measurement and recording and a pooled `summary.json`. For just the first comparison, train only `aligned` and add `--trained-on aligned` to the last command. All three input projects are still required.
