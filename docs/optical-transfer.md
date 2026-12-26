# Can I use the same collision model on another optical system?

We used the same collision models for four optical systems. **The same score cutoff gave different review loads.** With 100 simulated mergers, the combined model found 93 in 100 reviews at the reference settings and 88 after changes to both sampling and reconstruction. At its fixed cutoff it returned 89 proposals with 89 matches in the first case and 83 proposals with 80 matches in the second.

For new data, [check which depths are observable](optical-settings.md#check-the-scan-before-loading-images), keep a physical origin for each recording, then [normalize the linked observations](physical-tracks.md). Select a cutoff on labeled recordings from the instrument and check a negative control. A good calibration can align the coordinates even if a camera or a reconstruction changes what the detector sees.

## What changed between the four measurements?

We generated a single synthetic development recording (260748) with 200 centers per frame and 100 prescribed mergers in 6,000 frames at 4,000 frames/s. We rendered new synchronized holograms from exactly the same particle states for each setting, including background particles. Each field was 10.24 mm square. Camera separation was 21.45 mm. All four reconstructions covered the target interval of 0–102.3 mm. All 100 contacts were between 3.31 and 96.58 mm from the volume front. Every labeled in-volume center also fell inside the target interval.

| Setting | Pitch (µm) | Image size | Wavelength (nm) | Volume front (mm) | First plane (mm) | Planes × step (µm) | Depth from front (mm) |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| Reference | 10 | 1,024 × 1,024 | 632.8 | 74.9 | 74.9 | 1,024 × 100 | 0 to 102.3 |
| Pitch only | 12.8 | 800 × 800 | 632.8 | 74.9 | 74.9 | 1,024 × 100 | 0 to 102.3 |
| Other settings | 10 | 1,024 × 1,024 | 532 | 54.9 | 52.9 | 523 × 200 | −2 to 102.4 |
| Both changes | 12.8 | 800 × 800 | 532 | 54.9 | 52.9 | 523 × 200 | −2 to 102.4 |

The front and first plane are distances from the primary camera. We used the front as the event origin. The second pair of reconstructions starts **2 mm before** that origin. The projection sampled planes every 200 µm in all cases. HoloD3 used [scaled phase search](optical-settings.md#where-the-model-uses-wavelength) and corrected depth and diameter. Linker used depth splitting and [physical association distances](upstream.md#keep-the-tracking-distances-fixed-in-micrometres) unless specified otherwise.

This design separates lateral sampling from the group of other changes. For separate tests of wavelength, camera distance, depth spacing or a shorter interval, see the [nine measurements of another recording](optical-benchmark.md). Both studies use noise-free simulated images. Aberration, misregistration, noise, different motion and frame rates still require instrument-specific checks.

## Which mergers survive the change?

The [v6 fits](choose-detector.md) used recordings 260740–44 throughout. No model was refitted for a new setting. The first four numeric columns count distinct true contacts among the first 100 proposals per detector. We matched one-to-one within two frames, 100 µm in XY and 500 µm in depth. Average precision (AP) uses the whole ranking. This is a development comparison of one motion sequence. See the [independent evaluation](validation-results.md) for the earlier HoloD3 revision on other recordings.

| Setting | V6 as fitted | Velocity and onset | Ranked | Combined | Ranked AP | Combined AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 90 | 92 | 92 | 93 | 0.9416 | 0.9301 |
| Pitch only | 88 | 88 | 88 | 90 | 0.8795 | 0.9003 |
| Other settings | 92 | 93 | 93 | 94 | 0.9442 | 0.9589 |
| Both changes | 83 | 84 | 85 | 88 | 0.8716 | 0.8981 |

The starting point is the [triplet detector for delayed children](triplet-delays.md). The next column adds the [velocity correction](velocity-blend.md) and [onset model](triplet-onset.md). The standalone ranked list then [lowers the priority of likely duplicates](triplet-duplicates.md). The [combination](combined.md) uses the corrected triplets before this last adjustment and adds trajectory evidence.

Increasing the pitch from 10 to 12.8 µm changed the combined count from 93 to 90 with the original optics and from 94 to 88 with the other settings. The camera sampled the same physical field with fewer pixels per droplet.

Between the reference and both changes, **86** combined matches were shared, two were gained and seven were lost. Of the seven losses, two had a valid proposal below the review limit. Two more had only a looser match within five frames and 350 µm in XY, ignoring Z. Three had no nearby proposal even under that rule. These checks examine the final candidate list. They cannot tell which step prevented a candidate from reaching it.

We checked for ambiguous matches in the complete lists, including the two tracking controls. No single proposal qualified for two true contacts under the strict rule. Four low-ranked proposals qualified for two contacts under the looser rule. Both contacts already had separate matches in the first 100 proposals in each affected run. Removing those ambiguous edges would leave the set of reachable contacts unchanged.

## What if I use a fixed threshold?

The first count requires the correct identities of both parents and the child among the top 100 ranked triplets. The second gives the total number of strict matches possible by reviewing the entire combined list. The final two columns give the number of matching mergers divided by the number of proposals retained at each training cutoff. Cutoffs in the headings are rounded.

| Setting | Verified triplets in 100 | Reachable in combined list | Ranked at 0.93681 | Combined at 0.96802 |
| --- | ---: | ---: | ---: | ---: |
| Reference | 88 | 94 | 88/88 | 89/89 |
| Pitch only | 78 | 91 | 76/77 | 78/79 |
| Other settings | 86 | 98 | 89/89 | 88/88 |
| Both changes | 81 | 93 | 79/82 | 80/83 |

The fixed cutoffs come from [five development folds](detector-comparison.json), at 90% recall under the looser rule. We applied them unchanged, then counted **strict** matches. The denominator in the last two columns is the number of proposals above or equal to the cutoff. Each recording still has 100 true mergers.

How many of the same collisions did the combined model find? **83 of 100** appeared in the top 100 under every setting. At the fixed cutoff, 73 did. Each row below counts each labeled merger once.

| Combined detector | No setting | One | Two | Three | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 reviews | 5 | 0 | 3 | 9 | 83 |
| Fixed cutoff | 7 | 3 | 11 | 6 | 73 |

![Of 100 true mergers, 83 appear in the first 100 proposals under all four settings and 73 meet the fixed cutoff under all four.](optical-contacts.svg)

Each teal or orange mark represents one matched true merger. A gray dash indicates a miss. The numbers on the right count matches, excluding false alarms. The [aggregate record](optical-transfer.json) gives the counts for each four-way pattern under `paired_contact_patterns`.

A correct contact location can still be associated with the wrong particles. With both changes, the ranked detector matched 85 contacts by time and position. Only 81 had [both parents and the child verified](identity-review.md). Three had the wrong child and one had the wrong parents. Similarly, [pairing two proposed contact lists without labels](event-agreement.md#check-agreement-against-known-collisions) gave 89 pairs for the combined runs, of which 86 matched the same labeled event on both sides.

## Can I discard the optical settings after calibration?

We converted each linked table independently to six columns, reporting positions and diameters in µm and taking the volume front as depth zero. We ran both detectors on these files with the field size, measured depth range and frame rate. No images, wavelength, pitch, plane spacing, acquisition file or HoloD3 model were provided to either detector.

Within each setting and detector, the six-column table produced the same first 100 candidate IDs in the same order. It also recovered the same labeled contacts at both the cutoff and the 100-review limit. All candidate IDs agreed over the complete lists. Some scores differed by up to 0.003403 after the floating-point conversion. Average precision can therefore change even when the leading IDs agree.

For a closer comparison we also ran both inputs with [`--stable-depth-features`](physical-tracks.md#reduce-sensitivity-to-round-off-during-inference) on the combined model. This option reduces the effect of floating-point residuals from nearly linear motion. Across 67,953 paired proposal IDs, the number of different scores fell from 1,288 to 3. All three remaining differences occurred in the 10 µm, 532 nm case at rank 1,591 or lower in the indexed list. Strict match counts at both operating points stayed the same.

| Setting | Paired combined IDs | Unequal scores by default | Unequal scores with stable features | Stable matches in 100 |
| --- | ---: | ---: | ---: | ---: |
| Reference | 17,111 | 662 | 0 | 93 |
| Pitch only | 14,283 | 623 | 0 | 90 |
| Other settings | 20,704 | 3 | 3 | 94 |
| Both changes | 15,855 | 0 | 0 | 88 |

**To reproduce the physical export, use [`--via-micrometres`](physical-tracks.md#match-an-independent-conversion-to-micrometres) on the indexed input.** In the original comparison, differences in estimated XY position were under 0.031 µm in the top 100 combined proposals but reached 127.93 µm farther down the list. Stabilizing depth fits alone left that lateral difference. We therefore tried computing physical values before dividing by the model scales, matching the order of operations in the external file.

With this conversion and the original model settings, the normalized input checksums agreed for all four systems. Every candidate ID, rank, score, frame and predicted coordinate matched exactly for all 4,450 triplet proposals and all 67,953 combined proposals. After excluding the two absolute calibration columns, which record different origins, all 31 remaining triplet fields and all 64 remaining combined fields agreed exactly. It uses identical underlying observations and double-precision Parquet files. It does not imply better accuracy across cameras.

[Reporting a different depth zero](physical-tracks.md#report-depths-from-another-origin) after inference leaves the ranking unchanged.

## Measurements and track identities

| Setting | Detections | Matched centers | Depth MAE (µm) | Diameter MAE (µm) | Pairs observed | Same ID at 100 frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 1,217,484 | 1,176,358 | 98.94 | 1.16 | 720,163 | 696,135 |
| Pitch only | 1,203,082 | 1,172,814 | 139.51 | 1.44 | 714,386 | 687,019 |
| Other settings | 1,237,973 | 1,178,713 | 100.11 | 1.14 | 722,933 | 694,263 |
| Both changes | 1,208,510 | 1,173,961 | 137.79 | 1.43 | 715,781 | 688,422 |

We assigned measured positions to 1,200,000 true centers one-to-one within 80 µm in XY before calculating mean absolute error (MAE). Each frame used a maximum-cardinality assignment with minimum total lateral distance. This allows a close XY match with a large depth error. Of 749,775 true same-particle pairs 100 frames apart, “pairs observed” counts those with both endpoints matched. “Same ID” requires the tracker to give them one ID. Gaps in between are allowed.

## Comparisons on common observations

| From → to | Shared centers | Depth MAE (µm) | Shared endpoint pairs | Correct ID pairs | Shared contacts | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference → Both changes | 1,165,562 | 75.20 → 97.64 | 706,998 | 685,044 → 681,781 | 86 | 2 | 7 |
| Reference → Pitch only | 1,166,048 | 83.25 → 104.45 | 707,444 | 685,125 → 681,913 | 88 | 2 | 5 |
| Other settings → Both changes | 1,167,903 | 82.25 → 106.52 | 709,557 | 682,833 → 683,878 | 87 | 1 | 7 |
| Reference → Other settings | 1,170,907 | 73.01 → 70.76 | 714,406 | 691,888 → 687,572 | 92 | 2 | 1 |
| Pitch only → Both changes | 1,166,722 | 108.44 → 106.93 | 707,393 | 681,922 → 681,920 | 86 | 2 | 4 |

The depth comparison uses only centers found under both settings. The identity comparison uses only true endpoint pairs observed on both sides. The last three columns count matched **combined contacts** from the 100 reviews per run. Those counts use the full volume, independently of the particle comparison. Across the reference and both changes, median absolute depth error on shared centers went from 5.13 to 9.93 µm. Large errors push the corresponding means much higher.

## Holding distances fixed while linking

| Setting | Observed pairs | Same ID | Ranked matches | Combined matches | Combined AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both changes | 715,781 | 688,938 → 688,422 | 84 → 85 | 88 → 88 | 0.8864 → 0.8981 |
| Pitch only | 714,386 | 686,931 → 687,019 | 89 → 88 | 91 → 90 | 0.9150 → 0.9003 |

For each 12.8 µm measurement, we also linked the same detections using the original distances in sensor pixels. Arrows point from those distances to physical distances fixed at the 10 µm reference scale. The two runs for a row start with identical measurements. Holding the search distances fixed in µm preserves their physical meaning but does not guarantee more correct assignments. The [8 µm comparison](optical-benchmark.md#how-many-mergers-did-we-recover) gave a different result.

## Two additional ranking checks

| Setting | Ranked triplets | With rescoring | Combined | With rescoring | With post-fusion competition |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 92 | 91 | 93 | 92 | 93 |
| Pitch only | 88 | 86 | 90 | 89 | 90 |
| Other settings | 93 | 93 | 94 | 94 | 94 |
| Both changes | 85 | 85 | 88 | 88 | 88 |

We tried the [classifier trained with measurement perturbations](triplet-rescorer.md) on the same normalized inputs. Separately, we tried the [standalone duplicate rule](triplet-duplicates.md) once on the ordinary combined list after fusion. Counts use 100 reviews. Neither test established a consistent gain across settings. The main comparison uses the original choices. [Download the aggregate record](optical-transfer.json) for settings, model fingerprints, gains and losses, upper limits on recovery from the available proposals, and the two ranking checks.

## Repeat the four measurements

Start from the RA3D checkout with the [full installation and HoloD3 environment](upstream.md#install-the-two-environments), [native CPU extension](performance.md#speed-up-inference-on-a-cpu) and [four detector directories](combined.md#check-the-four-model-directories) under `models/`. Use the models fitted on **260740–44**, including the training ranks and onset fit. All four settings share one recording. To check the commands on a small example first, use the [128-frame simulation](simulation.md#change-the-optics-while-keeping-the-same-particle-motion).

### Generate the motion once

Use Bash in the same session for each block. Choose a new directory. This recipe changes the number of planned collisions and the seed from the [paper generator](simulation.md#regenerate-a-paper-scene). We used RA3D `ce73f4b` for generation and `fd65c31` for rendering and scoring, HoloD3 `06da6e5` and Linker `633c182`. The physical-table check used RA3D `72fa445`. The commands below use the current interface. Compare `particles_sha256` and `events_sha256` with the [measurement record](optical-transfer.json) before interpreting a difference.

```bash
R=runs/optics-260748
H=data/upstream/holod3
python -m ra3d.simulation.generate --project-root . --out-dir "$R/motion" \
  --theme collision_benchmark_low_rate --frames 6000 --seed 260748 \
  --target-particles 200 --target-planned-collisions 100 \
  --half-mixture-25um --half-mixture-coverage-collisions 50 \
  --half-mixture-candidates-per-pair 6000 --half-mixture-parent-lead-frames 1500 \
  --diameter-density-csv src/ra3d/config/simulation/diameter_distribution_260715.csv \
  --velocity-quantiles-csv src/ra3d/config/simulation/velocity_quantiles_260715.csv \
  --disable-natural-collisions --small-particle-y-jitter --refresh-source
P="$R/motion/labels/particles.csv"
T="$R/motion/labels/collision_events.csv"
sha256sum "$P" "$T"
```

### Measure each optical system

The loop renders 24,000 synchronized pairs in total. Each acquisition gets its own directory. Physical labels stay unchanged when pixel pitch changes. The audit compares each observation against the simulated particles separately from collision inference.

```bash
for arm in reference pitch other changed
do
  D="$R/$arm"
  front=74900
  optics=()
  if [[ $arm == pitch || $arm == changed ]]; then
    optics+=(--pixel-pitch-um 12.8 --image-size-px 800 --fft-padding-side 1200)
  fi
  if [[ $arm == other || $arm == changed ]]; then
    front=54900
    optics+=(--wavelength-um 0.532 --volume-front-um "$front" --reconstruction-start-um 52900
             --slice-count 523 --slice-spacing-um 200 --minip-slice-step 1)
  fi
  python examples/render_optical_sequence.py --particles "$P" --end-frame 6000 \
    --output "$D" --device cuda:0 "${optics[@]}"
  ra3d inspect-optics --acquisition "$D/holod3.yaml" --event-origin-um "$front" \
    --depth-min-um 0 --depth-max-um 102300 --require-coverage
  ra3d detect --holod3-root "$H" --holod3-python "$H/.venv/bin/python" \
    --acquisition "$D/holod3.yaml" --phase-overlap-scaled --device cuda:0 \
    --cpu-threads 2 --output "$D/phase"
  ra3d link --particles "$D/phase" --estimates rim --depth-repair split \
    --compact --physical-gates --output "$D/link"
  python examples/audit_linked_tracks.py --scene-id 260748 --frames 6000 \
    --link-run "$D/link" --particles "$P" --particles-per-frame 200 \
    --truth-xy-um --xy-gate-um 80 --volume-front-um "$front" --output "$D/audit"
  ra3d normalize-tracks --link-run "$D/link" --fps 4000 --event-origin-um "$front" \
    --output "$D/normalized"
  input=(--link-run "$D/normalized" --scene-id 260748 --event-origin-um "$front"
         --cpu-threads 4 --tree-device native --compact)
  ra3d infer-triplets "${input[@]}" --model models/contact-delayed --onset-model models/onset \
    --blend-velocity --downrank-duplicates --output "$D/ranked"
  ra3d infer-combined "${input[@]}" --models models --output "$D/combined"
done
```

For the two sensor-distance controls, reuse the corresponding `phase` directories for `pitch` and `changed`. Repeat the steps from `link` onward in fresh output directories, omitting `--physical-gates`. No new images are needed.

### Compare the same particles and events

This example compares [tracking on shared particles](upstream.md#compare-two-tracking-runs-on-shared-particles) between the reference and the pitch change. Repeat it with `left=other` and `right=changed` to check the pitch change at the second wavelength and depth grid.

```bash
left=reference
right=pitch
A="$R/$left"
B="$R/$right"
python examples/compare_tracking_audits.py --particles "$P" --lag 100 \
  --reference "$A/audit" "$A/link/trajectory3d.parquet" \
  --other "$B/audit" "$B/link/trajectory3d.parquet" \
  --output "$R/$left-$right-tracking.json"
```

Compare all four predictions with the same truth labels. Pass both the training cutoff and the review limit. You can run this part separately on saved Parquet files without the holograms.

```bash
for method in ranked combined
do
  cutoff=0.9368062466790762
  if [[ $method == combined ]]; then cutoff=0.9680176261889857; fi
  inputs=()
  for arm in reference pitch other changed
  do
    inputs+=(--run "$arm" "$R/$arm/$method/predictions.parquet" "$cutoff")
  done
  python examples/compare_detectors.py --scene-id 260748 --frames 6000 --truth "$T" \
    "${inputs[@]}" --review-budget 100 --output "$R/compare-$method"
done
```

Read the `strict` rows in `points.csv`. The `fixed` and `budget_100` selections answer different questions. In [the per-event table](choose-detector.md#which-mergers-did-the-new-model-find), sum `strict_selected` over the four runs for each true event. From the project directory, this prints how many contacts were recovered under zero, one, two, three or four settings.

```python
import pandas as pd

rows = pd.read_parquet("runs/optics-260748/compare-combined/events.parquet")
by_event = rows.pivot(index=["selection", "collision_event_id"], columns="method", values="strict_selected")
assert by_event.shape == (200, 4) and by_event.notna().all().all()
for name, group in by_event.groupby(level="selection"):
    print(name, group.sum(axis=1).value_counts().reindex(range(5), fill_value=0).to_list())
```

For the v6 model as fitted, repeat `infer-triplets` without `--blend-velocity`, `--onset-model` or `--downrank-duplicates`. To measure the effect of duplicate ranking alone, omit only `--downrank-duplicates`. Use fresh output directories. For all cutoffs, see `operating_points.cutoffs` in the [results](optical-transfer.json).

### Check the physical-table route

In the measurement loop, a standalone file can replace the link directory at inference. Let `p` be the pitch, `s` the plane spacing and `z0` the first plane minus the distance to the volume front, all in µm. Copy `track_id` and `frame` from `link/trajectory3d.parquet` unchanged. Write four more columns with double precision.

| Column | Value |
| --- | --- |
| `x_um`, `y_um` | `x * p`, `y * p` |
| `z_um` | `(z - 1) * s + z0` |
| `diameter_um` | `diameter_px * p` |

These coordinates already use the front as zero. Run [physical-table inference](physical-tracks.md#score-a-table-in-one-command) with `--event-origin-um 0 --fps 4000 --field-width-um 10240 --scene-id 260748`. Use `--depth-min-um 0 --depth-max-um 102300` for reference and pitch, and `--depth-min-um -2000 --depth-max-um 102400` for the other two settings. Retain the detector options from the loop. The scoring step sees only the six columns, field dimensions, frame rate and depth limits.

To repeat the float64 check from RA3D `f9de610`, normalize each original sensor link directory again with `--via-micrometres` and the original volume front. Alternatively pass `--link-run "$D/link" --normalize --via-micrometres --event-origin-um "$front" --fps 4000` directly to each detector, keeping its scene ID and model options. Compare with the six-column file above. Leave `--stable-depth-features` off for this check. For the separate depth stability comparison, omit `--via-micrometres` and use `--stable-depth-features` on both combined runs.
