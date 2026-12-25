# From tracks to a first collision review

Run the pretrained 3D collision model on 20 tracks and 35 synchronized image pairs. You will get a ranked list of proposed events, the trajectory and image measurements behind each proposal, and a way to inspect them. This exercise uses a short excerpt of synthetic scene 260745. It needs a CPU and no particle detector, training job or separate tracking installation.

If you already have your own data, start with the [input checklist](custom-data.md). To measure accuracy against complete event truth, use [reproduction](reproduction.md).

## Install and check the inputs

Use a source checkout and Python 3.12. The commands below use a POSIX shell. Run the remaining examples from the repository root in the activated environment.

```bash
git clone https://github.com/dainakai/RA3D.git
cd RA3D
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
ra3d --help
```

For a quick offline check after installation, use the included [numerical fixtures](../tests/fixtures/README.md). This step can be skipped if you want to go straight to inference.

```bash
ra3d candidates --tracks tests/fixtures/paper_tracks.parquet \
  --output runs/fixture/wide.parquet
ra3d features --kind static --tracks tests/fixtures/paper_tracks.parquet \
  --candidates runs/fixture/wide.parquet --output runs/fixture/static.parquet
```

Both commands should report **148 rows**. The second computes trajectory features on every supplied candidate. The normal inference pipeline first screens the candidates. This check uses a different set of tracks from the image demo below.

## Run the collision model

The two download tiers contain about 82 MB before extraction. Use `--plan` to see the file list and byte count first. The second command fetches the files and extracts the paired images. The larger `holograms` tier is unnecessary.

```bash
ra3d download --tier demo --tier models --output data --extract --plan
ra3d download --tier demo --tier models --output data --extract
ra3d validate-acquisition data/demo/acquisition.yaml
```

Expect 35 frames, `dual_phase_retrieval`, a pitch of 10 µm/pixel and a slice spacing of 100 µm. The demo supplies only smoothed trajectories. Use them for both candidate generation and feature extraction. For full acquisitions, [the two-table workflow](custom-data.md#choose-which-tracks-define-a-candidate) also accepts the original linked tracks. Keep the frame numbers supplied with the excerpt.

```bash
ra3d infer --tracks data/demo/tracks.parquet \
  --acquisition data/demo/acquisition.yaml --model data/models/paper \
  --scene-id 260745 --device cpu --cpu-threads 2 --output runs/first
python examples/inspect_run.py runs/first --top 3
```

The [inspection script](../examples/inspect_run.py) checks the number of predictions, accounts for all nine requested frames of each acquired image window and joins the predictions back to the feature table. Here is what a CPU run with the bundled recipe and the published model produced.

| File under `runs/first/` | Rows | What to check |
| --- | ---: | --- |
| `wide.parquet` | 177 | Each row proposes one pair of tracks and one possible collision frame. |
| `static77.parquet` | 129 | 97 candidates passed the tighter gate. The screen retained 32 of the other 80. |
| `image_features.parquet` | 33 | The top quarter by static score requested 33 × 9 crops. RA3D rendered 281 and skipped 16. |
| `paper92.parquet` | 115 | All 33 image candidates and 82 additional candidates selected from trajectory evidence reached the final model. |
| `predictions.parquet` and `predictions.csv` | 12 each | These are the same 12 proposals in two formats. Review them before counting any as collisions. |

The `positive_groups` fields in `run.json` are zero during inference because the model receives no training labels. The counts relevant here are `total_groups`, `selected_rows` and the policy counts.

**Why the supplied demo predictions differ.** The file `data/demo/predictions.parquet` contains proposals selected for review from a full-scene analysis. Recomputing the smaller scene changes the competing tracks, the image budget and the score percentiles. It also uses a single trajectory table. In this run both lists contain 12 proposals but only one common raw candidate ID. Compare against the stage counts above for a workflow check. Estimating average precision (AP) requires the [complete scene and truth](reproduction.md).

## Inspect one proposal

In the CPU example, the first proposal has `candidate_id` **`260745:17469:17454:5266`**. Track 17469 ends near track 17454. Frame 5266 is the source candidate. The coordinate model moves the estimated event to frame 5267. To find the source evidence in `paper92.parquet`, join on the two track IDs and **the raw frame 5266**. The inspection script does this for every proposal.

- `pre_kin_both_count = 10` means both trajectories had observations in all ten preceding frames.
- `image_enriched = 1` and `rendered_pre_frames = 9` mean all nine requested pre-event image crops were available. In this example the two trajectories shared a segmented component in zero of those crops. The next proposal shared one in all nine. A persistent shared component can indicate that one particle was tracked as fragments. Inspect the images to distinguish this from a merger.
- `score` near 1 puts a proposal near the front of this scene's queue. Even a scene without any true collisions can have a top-ranked proposal. Neither the score nor the number of rows is a collision rate.

Inspect trajectories and reconstruct a movie locally with the [review app](review.md).

```bash
ra3d review --run runs/first --device cpu
```

Use the address printed in the terminal. Compare the two tracks before and after the raw candidate frame. If one leaves the field of view, a track swaps identity or the images do not resolve the outcome, record your uncertainty. The workspace is `runs/first/review/`. Stop the app with Ctrl+C.

## Reuse the work

To repeat just the final classifiers, relation attention, selection and coordinate correction, use the saved full table. This avoids new image reconstruction. Keep every candidate from a single scene in its original order.

```bash
ra3d predict --features runs/first/paper92.parquet --model data/models/paper \
  --scene-id 260745 --output runs/rescored.parquet --device cpu --cpu-threads 2
```

The command also writes `runs/rescored.audit.json`. With the same environment and model, the event IDs and ranks should agree with `runs/first/predictions.parquet`. The [model guide](algorithm.md) explains the two top-20 selections and how raw candidates become events.

For a new experiment, keep the model, acquisition, trajectories, run directory and download receipt together. Use a fresh output directory whenever the inputs change. See [common problems](custom-data.md#common-problems) if the run stops or produces no proposals.
