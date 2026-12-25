# Which particles merged?

If you need examples where you can trace both parents and the child, first choose a minimum collision score. Then sort the remaining proposals by `identity_score` in the [review app](review.md#review-likely-particle-identities). Check each parent at `parent_frame` and the child at `child_frame`. The estimated time of contact can differ from both.

On five synthetic development recordings, 7,872 of the first 8,000 proposals in identity order had all three IDs verified against a matched collision. In collision order, 7,685 did. **Most of the gain came from selecting observations with complete labels.** Keep collision order if the aim is to locate as many events as possible or measure their timing.

## How to interpret the score

The [v5 training option](triplet-offsets.md#check-the-observed-particle-identities) fits a separate classifier on the 277 motion features. A positive example needs a nearby merger and a match to its two parents in either order and its child at the observed frames. The [training code](../src/ra3d/triplet_model.py) fits 220 boosting rounds with up to 23 leaves per tree, at least 20 samples per leaf, learning rate 0.07 and L2 penalty 2. It uses the [motion verifier's training weights](triplet-robustness.md#what-changes-during-training).

Only training and evaluation use the source particle mapping. A missing association precludes a verified positive, so the score can favor observations that are easier to map. Treat it as a way to order reviews. It has no probability calibration on experimental data.

Scoring identities leaves the collision scores and contact estimates unchanged. We compared 433,952 proposals across nine input conditions and five recordings with the corresponding v4 outputs. All existing fields matched exactly. On the original inputs, projected and strict 3D average precision remained [0.98455 and 0.96616](triplet-offsets.md#what-changed-on-five-development-recordings).

## Compare two review orders

We used 10,000 simulated mergers across recordings 260740–260744. For each recording we trained on the other four. We pooled the predictions and chose the highest collision cutoff that recovered 9,000 mergers under the projected criterion. This left 9,013 proposals. The cutoff and review counts describe these development recordings. Choose a cutoff on separate labeled data for a new experiment.

For each review limit we took the highest scores in each order from the same 9,013 proposals. Tied scores stay together, which can leave some review slots unused. Within each recording, we matched each subset to the truth one to one in the original collision order. Only then did we check the source IDs. A projected match allows five frames and 350 µm in XY with no Z limit. A strict match allows two frames, 100 µm in XY and 500 µm in Z.

| Reviews | Verified in collision order | Verified in identity order | Additional verified triplets |
| ---: | ---: | ---: | ---: |
| 4,500 | 4,472 | 4,494 | 22 |
| 7,000 | 6,827 | 6,948 | 121 |
| 8,000 | 7,685 | 7,872 | 187 |
| 8,500 | 8,101 | 8,255 | 154 |
| 9,013 | 8,487 | 8,487 | 0 |

At 8,000 reviews the lists shared 7,495 proposals. The verified fraction increased from 96.06% to 98.40%. Keeping the original matches from the full shortlist gave the same verified counts. With a separate limit of 1,600 per recording, each recording gained between 29 and 48 verified triplets.

| Outcome under projected matching | Collision order | Identity order |
| --- | ---: | ---: |
| Both parents and child verified | 7,685 | 7,872 |
| At least one source ID missing | 207 | 46 |
| All three IDs available, at least one disagrees | 107 | 78 |
| No event match | 1 | 4 |

The number of unknown cases fell by 161. We cannot tell how many of these observations had correct identities. Known disagreements fell by 29, while unmatched proposals increased by three. Matches with the exact contact frame fell from 7,918 to 7,876.

## Reproduce the audit

Follow the [v5 training example](triplet-offsets.md#check-the-observed-particle-identities) with [the five full recordings](../examples/phase-training.yaml) and `--save-fold-models`. Run this Bash example from the repository root with the standalone predictions for each omitted recording.

```bash
model=models/triplets-identity
cutoff=0.9312908099287027
scenes=()
for s in 260740 260741 260742 260743 260744; do
  scenes+=(--scene "$s" "$model/folds/scene$s.parquet" \
    "data/labels/train/seed$s/collision_events.parquet" \
    "runs/$s/audit/mapping.parquet" "$cutoff")
done
python examples/audit_triplet_identities.py "${scenes[@]}" \
  --identity-budget 4500 7000 8000 8500 9013 --output runs/identity-audit
```

Read `events.parquet` for the original matches. In `summary.json`, each entry in `identity_budgets` reports overlap between lists, the effective cutoff and unused slots for each order. Compare `rematched` for assignments recomputed within each subset and `fixed` for assignments inherited from the full shortlist. The [audit script](../examples/audit_triplet_identities.py) reports projected and strict outcomes separately.

## How sensitive is the result to the tracks?

For this second comparison we used a collision cutoff of 0.5 in every condition, so the clean list grew to 9,710 proposals. All counts below refer to 8,000 reviews and projected matches. The [perturbations](triplet-robustness.md#which-measurement-errors-mattered) affect linked observations, with seed 622913. The last two rows change the source of the tracks from the same holograms. The models stay fixed.

| Input | Verified in collision order | Verified in identity order |
| --- | ---: | ---: |
| HoloD3 at the calibrated first plane | 7,685 | 7,873 |
| Drop 5% of measurements | 7,614 | 7,819 |
| Break 2% of links | 7,641 | 7,833 |
| Add XY noise | 7,680 | 7,863 |
| Add depth noise | 7,643 | 7,840 |
| Add diameter noise | 7,534 | 7,757 |
| All five changes | 7,303 | 7,543 |
| HoloD3 at the historical first plane | 7,678 | 7,843 |
| Published tracks | 6,523 | 6,687 |

With all five changes, unmatched proposals increased from 46 to 67 and exact frames fell from 7,184 to 7,084. All conditions share the same underlying trajectories. This comparison gives no independent estimate of field performance.

## Model size and running time

The [numeric export](triplet-offsets.md#export-a-small-inference-model) of the five-recording fit grew from 652,955 bytes for v4 to 783,997 bytes for v5. The original fitted v5 files occupied 14,079,577 bytes excluding saved folds. Training v5 including the five omitted-recording fits took 568 seconds on eight CPU threads.

On recording 260740, adding the identity classifier increased median prediction time from 0.634 to 0.652 seconds for 6,000 frames and from 1.354 to 1.416 seconds with all five changes. Each numeric model excluded that recording. We timed 12 alternating pairs after one warm-up on four pinned Intel Core i7-14700K cores with native search, excluding model loading and file I/O. Other jobs shared the machine during part of the run. The [numerical record](identity-review.json) includes the model and input hashes, per-recording comparisons, strict counts and individual times.

That comparison used scikit-learn for the 277-input models. In a [separate paired benchmark with the current CPU extension](performance.md#accelerate-the-motion-and-contact-models), accelerating those models reduced v5 prediction time from 0.657 to 0.610 seconds.
