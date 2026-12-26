# Do two runs find the same contacts?

Use `ra3d compare-events` when two runs describe **the same recording or the same simulated motion**. It pairs proposals by time and physical position. It can compare different measurement settings, calibrations or collision detectors without images, fitted weights, particle labels or a shared numbering system for the tracks.

Agreement measures repeatability. Both runs can miss the same collision or propose the same false alarm. To measure recall and precision, use [independent contact labels](choose-detector.md). To study measurement noise before linking, [check consecutive particle positions](measurement-consistency.md).

## Compare two lists without images

Run both detectors in the [physical table example](physical-tracks.md#score-a-table-in-one-command). The table already reports positions relative to the front of the volume, so in both runs this plane is at 0 µm. The command below uses the first two proposals in each list.

```bash
python -m ra3d compare-events --reference runs/direct/ranked --other runs/direct/combined \
  --reference-origin-um 0 --other-origin-um 0 --review-budget 2 \
  --output runs/direct/agreement
```

Expect two pairs, at frames 36 and 92. You can use either a compact run or a full review directory. Each must contain the original `run.json` and `predictions.parquet` from calibrated triplet, combined or trajectory inference. The command verifies each prediction table against the checksum in its run record and checks the row count, rank order, units and calibration.

For real measurements, choose a limit from the number of proposals you can inspect. `--review-budget 100` takes a prefix of at most 100 proposals **per run**. If a group with equal scores crosses the limit, the whole group stays out. To compare proposals at or above a score, replace the budget with `--threshold 0.9`, for example. Verify how the two models score candidates before comparing their lists at a single cutoff.

## Align the two coordinate systems

The positions of the cameras can differ. Choose **one physical plane**, then specify its position in each input's depth coordinates. RA3D reads the scoring origin of each run, adds it to each reported depth and subtracts the chosen plane. Scores, ranks and times stay fixed. See [reporting depths from another origin](physical-tracks.md#report-depths-from-another-origin) for the convention.

In the [two-camera simulation](simulation.md#change-the-optics-while-keeping-the-same-particle-motion), the same front of the particle volume is 74,900 µm from the reference camera and 54,900 µm from the other camera. The second reconstruction starts at 52,900 µm. Use **54,900** for the common plane on that side.

```bash
python -m ra3d compare-events --reference runs/reference/combined --other runs/changed/combined \
  --reference-origin-um 74900 --other-origin-um 54900 --review-budget 2 \
  --output runs/optical-agreement
```

Both contacts pair in the 128-frame example even though their score order reverses. At frame 36 the lateral distance is 1.41 µm and the depth difference is −3.33 µm. At frame 92 the distances are 0.02 µm laterally and −13.20 µm in depth.

The command checks that the scene ID and frame rate agree. You must also ensure the same frame numbering and time zero, registered XY coordinates in µm, and the same positive depth direction. The program does not estimate a translation, rotation or clock offset. A matching scene number alone cannot establish synchronization.

## Read the paired and unpaired proposals

| Output | What to inspect |
| --- | --- |
| `pairs.csv` | Candidate IDs, ranks, scores, frames and registered coordinates for both runs. `delta_frames` and `delta_z_um` are other minus reference. `xy_distance_um` is a radial distance. |
| `reference_only.csv`, `other_only.csv` | Unpaired proposals, in each run's original order. A positive `possible_partners` means another proposal took an eligible partner. |
| `agreement.json` | Selected, paired and unpaired counts, ambiguous neighborhoods, origins, tolerances and checksums. Displacement summaries describe paired rows only. |

Each eligible pair must differ by at most two frames, 100 µm in XY and 500 µm in depth, including the limits. Change the three limits with `--frame-tolerance`, `--xy-tolerance-um` and `--z-tolerance-um`. Use zero frames for an exact time match. Use positive spatial tolerances.

The [assignment](../src/ra3d/event_agreement.py) first finds as many one-to-one pairs as possible. Among assignments of that size, it minimizes the sum of squared frame differences, lateral distances and depth differences, each divided by its tolerance before squaring. With exact time matching the time term is zero. A score controls inclusion in the comparison. It contributes no distance. Equally good assignments may pair individual proposals differently.

The report gives the Jaccard overlap as `paired / (selected_reference + selected_other − paired)`. It is undefined (`null`) when both lists are empty. Check the two unpaired files before interpreting a small median displacement. Two lists can have close agreement on a small shared subset and many different detections outside it.

## Check agreement against known collisions

In a development simulation with 100 prescribed mergers in 6,000 frames (260748), we remeasured the same motion at 10 µm and 12.8 µm pitch. We also changed the wavelength from 632.8 to 532 nm, the camera distance, the first plane and the depth step. HoloD3 used its scaled phase search. Both tracking runs used physical distances. Both combined models used the same four fits from recordings 260740–44.

At 100 reviews per run, **89 proposals paired**, leaving 11 unmatched in each list. The paired median distance was 5.02 µm in XY and the median absolute difference in depth was 11.41 µm. When we checked the labels separately, only **86 pairs** matched the same known merger in both runs. One pair matched a label only in the second run. Neither member of the remaining two pairs matched a label under the strict 3D rule.

The [comparison record](event-agreement.json) includes the two examples, both detectors and an additional comparison changing only the lateral sampling. In that file, `pitch` keeps the original wavelength, camera distance and depth grid. `changed` varies all four settings together. `independent_label_check` uses the same time and distance tolerances to compare each list separately with the labels. Its `left_only` and `right_only` fields count paired proposals with a successful label match on just one side.

See the [four measurement settings and changes in coverage](optical-transfer.md) for the full comparison, including lost events with eligible candidates below the review limit.
