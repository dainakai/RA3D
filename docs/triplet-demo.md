# Inspect two mergers and a crossing on a CPU

[Get the v0.2.0 weights and check the installation](release-0.2.0.md#downloads) · [Compare methods](comparison.md)

Try this example with a [fitted triplet model](triplet-delays.md#fit-and-run) or its numeric export. The commands assume the model is in `models/contact-delayed`. Use its actual path if it is elsewhere. The [published image model](getting-started.md) uses a different input and has its own demo.

The script creates 128 frames of linked tracks locally. It needs no hologram download or GPU. The example tests the file format, calibration and matching rules. Use [held-out recordings](triplet-delays.md#what-changed-in-development) to measure accuracy.

To see why a track ID alone can mislead, [generate the overlap example](review.md#try-a-case-where-a-track-changes-identity) and compare the measured parent and child in the review app.

## Generate tracks and run inference

After [installation](../README.md#install), run these commands at the root of the source tree.

```bash
python examples/make_triplet_demo.py --output runs/pair-demo
ra3d infer-triplets --model models/contact-delayed --scene-id 42 \
  --tracks runs/pair-demo/tracks.csv --blend-velocity \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 2 --output runs/pair-demo/predicted
```

The [generator](../examples/make_triplet_demo.py) writes `tracks.csv` with 470 observations and `truth.csv` with two contacts. Only the evaluation step reads the contacts. The synthetic parents approach their shared volume center, then one child continues along that path. The child's diameter cubed equals the sum of the two parents' cubed diameters.

To check the input before scoring it, [inspect the unsmoothed tracks](custom-data.md#inspect-a-recording-before-inference). Every track has a constant diameter. Each merger creates a new child ID, so this file contains two mergers and no within-track diameter changes.

| Frame | What to look for |
| ---: | --- |
| 36 | Parents 11 and 12 merge. Child 13 appears at the contact. Slice 303 gives a depth of (303 − 1) × 100 = 30,200 µm. |
| 64 | Tracks 31 and 32 cross in projection. Their depths differ by 6,000 µm, and both tracks continue. |
| 92 | Parents 21 and 22 merge. Child 23 first appears at frame 94, two frames after contact. |

In `predicted/predictions.csv`, find `child_track_id`, `child_frame` and `candidate_frame`. The first frame identifies the measured child. The second estimates the time of contact. For a visual check, use `ra3d review --run runs/pair-demo/predicted`.

## Compare two matching rules

```bash
ra3d evaluate --predictions runs/pair-demo/predicted/predictions.parquet \
  --truth runs/pair-demo/truth.csv --review-budget 1 2 --output runs/pair-demo/projected
ra3d evaluate --predictions runs/pair-demo/predicted/predictions.parquet \
  --truth runs/pair-demo/truth.csv --protocol 3d --frame-tolerance 2 \
  --xy-tolerance-um 100 --z-tolerance-um 500 --review-budget 1 2 --output runs/pair-demo/xyz
```

Read `review_budgets` in each `metrics.json`. With the [v6 fit on five development recordings](triplet-delays.json), we obtained two proposals and no proposal at the crossing. Both mergers matched under the projected rule. Only the first matched under the stricter rule.

The second proposed contact was at frame 94 and Y = 6,520 µm. The annotation is at frame 92 and Y = 6,400 µm. The timing error is exactly the allowed two frames. The 120 µm position error exceeds the 100 µm XY tolerance. The difference here comes from the tighter XY tolerance even though the depth estimate is within 5 µm.

To isolate the delay, repeat in a new directory with `--delay 0` on the generator command. The input then contains 472 observations with identical contact annotations. In this run both proposals matched under both rules. Other fits can choose different observations.
