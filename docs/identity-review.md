# Which particles merged?

If you need examples where you can trace both parents and the child, first choose a minimum collision score. Then sort the remaining proposals by `identity_score` in the [review app](review.md#review-likely-particle-identities). Check each parent at `parent_frame` and the child at `child_frame`. The estimated time of contact can differ from both.

On five synthetic development recordings, 7,872 of the first 8,000 proposals in identity order had all three IDs verified against a matched collision. In collision order, 7,685 did. **Most of the gain came from selecting observations with complete labels.** Keep collision order if the aim is to locate as many events as possible or measure their timing.

## Find a later observation of the child

An observed track ID can persist across a merger. The particle in that track can still be a parent at the estimated contact frame. With a fitted v5 or [v6 model](triplet-delays.md#fit-and-run), add `--suggest-identities` to look for a later view of the child. The original event, scores, IDs, coordinates, contact time and rank stay in the output.

```bash
ra3d infer-triplets --model models/contact-delayed --scene-id 42 \
  --tracks runs/42/link/trajectory3d.parquet --blend-velocity --suggest-identities \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 4 --output runs/42/later
```

Use your own acquisition values. This option needs no additional training, particle labels or images. In the [review app](review.md#compare-a-later-child-observation) select **Only with a later child** to find these candidates, then switch between the two sets of observations. For analysis, read the Parquet table to retain exact integer track IDs with blank fields.

```python
import pandas as pd

events = pd.read_parquet("runs/42/later/predictions.parquet")
later = events.loc[events.suggested_identity_score.notna()]
keys = ["parent_frame", "small_parent_track_id", "large_parent_track_id", "child_frame", "child_track_id"]
columns = ["candidate_id", "candidate_frame", "score", "identity_score", *keys]
columns += ["suggested_" + k for k in [*keys, "identity_score"]]
print(later[columns].head(5).to_string(index=False))
```

Read the two sets of observations separately. For the alternative, look up both suggested parents at `suggested_parent_frame` and the suggested child at `suggested_child_frame` in the raw tracks. Blank fields mean no qualifying alternative. Each row still counts as one candidate. If you combine detectors, the suggestion belongs to the supporting triplet and its `triplet_frame`. A base event can have a different contact estimate.

**An example from recording 260740.** RA3D placed event `260740:T:1017:1964` at frame 1017 with collision score 0.99943. In the simulation the actual contact was at 1018. Both observations use parent tracks 1927 and 1964 and child track 1964.

| Which observations | Parent frame | Child frame | Identity score | Source particle mapped to track 1964 at the child frame |
| --- | ---: | ---: | ---: | --- |
| Original | 1016 | 1017 | 0.87769 | 1021, a parent |
| Suggested | 1008 | 1019 | 0.99260 | 1218, the merged particle |

The [selection code](../src/ra3d/triplet_support.py) examines only observations removed by the original event during duplicate suppression. Each belongs to the first higher-ranked event that excluded it, within five frames, 350 µm in XY and 2,000 µm in Z at the measured child positions. At least one parent ID must agree, in either size order. The alternative must place its parents before the estimated contact and its child at or after it, strictly later than the original child. The highest identity score must exceed the original by more than 0.01. Ties follow collision rank and then the original candidate order.

### What improved in the identity audit

We used the [five development recordings](triplet-delays.md#what-changed-in-development) with calibrated HoloD3 tracks, scene-excluded v6 fits and velocity correction. We kept the top 10,000 candidates in collision order and matched locations one to one within two frames, 100 µm in XY and 500 µm in Z. We then substituted the suggested observations wherever available. A verified match requires both parent source IDs in either order and the child source ID to agree with the assigned event.

| Input | Suggestions | Matched events | Verified originally | Verified with suggestions | Gained / lost verification |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original tracks | 290 | 9,585 | 8,876 | 8,959 | 86 / 3 |
| Remove 5% of observations | 298 | 9,451 | 8,659 | 8,761 | 105 / 3 |
| Break 2% of links | 338 | 9,540 | 8,812 | 8,905 | 97 / 4 |
| Perturb diameters by 2% SD | 554 | 9,454 | 8,626 | 8,789 | 166 / 3 |
| All five perturbations | 665 | 9,148 | 8,189 | 8,410 | 225 / 4 |

On the original tracks, known disagreements fell from 274 to 190 and incomplete mappings rose from 435 to 436. Three originally verified triplets lost verification. The change concerns **which observations identify a matched event**. All 9,585 strict location matches stayed fixed. Inspect a suggestion before adopting it.

We selected the rule on the original tracks and a [first perturbation draw](triplet-robustness.md#check-sensitivity-on-saved-folds). The four perturbed rows above use a second draw, seed 622913, on the same five recordings. The [per-recording counts and timing](later-observations.json) describe synthetic development data. With four CPU threads on recording 260740, median inference with a loaded native model took 0.499 s without suggestions and 0.507 s with them over 12 alternating pairs after warm-up.

### Reproduce the comparison

Run the [v6 training command](triplet-delays.md#fit-and-run) with `--save-fold-models`. The following Bash example uses its fitted models and [calibrated tracks and mappings](phase-training.md#prepare-five-development-scenes). The cutoff selects the 10,000 reviews in the original development comparison. Choose a threshold independently for a new experiment.

```bash
scenes=()
for s in 260740 260741 260742 260743 260744; do
  ra3d infer-triplets --model "models/triplets-delayed/folds/scene$s" --scene-id "$s" \
    --tracks "runs/$s/link/trajectory3d.parquet" --blend-velocity --suggest-identities \
    --measurement-first-plane-um 74900 --event-origin-um 74900 \
    --cpu-threads 4 --output "runs/$s/later" || exit 1
  scenes+=(--scene "$s" "runs/$s/later/predictions.parquet" \
    "data/labels/train/seed$s/collision_events.parquet" \
    "runs/$s/audit/mapping.parquet" 0.28003786204935377)
done
python examples/audit_triplet_identities.py "${scenes[@]}" \
  --compare-suggestions --output runs/later-audit
```

Read `overall` and `suggestions.after` in `summary.json`. The audit writes `events.parquet` and `with_suggestions.parquet` and checks that both tables retain identical event assignments. Join them on `scene_id` and `candidate_id`. The second table flags substitutions with `used_suggestion`.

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
