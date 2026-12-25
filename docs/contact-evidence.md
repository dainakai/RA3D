# Did the particle merge or did the track break?

**Look for two particles before contact and a plausible child afterward.** A tracking gap can look like a merger when one track ends near another. The `inspect-contacts` command looks for a new track that could continue the motion of either incoming particle. It also measures changes in size and motion from the raw observations. It leaves the input proposals, scores and review order unchanged.

## Inspect a run

Use a completed [combined run](triplet-ranking.md#choose-a-weight), standalone [triplet run](triplets.md) or trajectory run made with a separate raw `--candidate-tracks` file. For example, after the combined run for scene 42, use the same raw file to inspect proposals with scores of 0.5 or higher.

```bash
ra3d inspect-contacts --run runs/42/weighted \
  --tracks runs/42/link/trajectory3d.parquet \
  --min-score 0.5 --output runs/42/inspection
```

Omit `--min-score` to inspect all proposals. The example cutoff only limits the output. Choose a new output directory. The command compares the SHA-256 digest of the raw file with the one recorded at inference. Smoothing, converting to another format or sorting and saving the file changes that digest. A directory of individual track files has no recorded digest. Use a single raw CSV or Parquet file when running inference.

Open `contacts.csv` or read `contacts.parquet` and find the same `candidate_id` in the [review queue](review.md). Use Parquet to preserve large integer IDs and missing values. The file `inspection.json` records the scene, sampling units, row counts, cutoff and input and output hashes. Older trajectory runs lack a prediction checksum. For those runs `verified_predictions` is false, even when the raw file, row count and scene agree.

## Read a row

All frame offsets refer to the estimated contact frame `candidate_frame`. For a triplet, A and B are the nominated small and large parents and C is the measured child. For a trajectory pair, A is the disappearing track, B the survivor and C the same survivor after contact. A combined row uses triplet IDs when all three are present. The `source` column identifies the interpretation.

| Question | Fields to inspect | Interpretation |
| --- | --- | --- |
| Were both parents visible? | `both_visible_frames`, `either_visible_frames`, `alternating_frames` | Over frames −14 through −1, count frames with both IDs, frames with at least one, and adjacent transitions from only A to only B or vice versa. Frequent switching warrants a check for a single particle split across IDs. |
| Did the child grow? | `a_diameter_um`, `b_diameter_um`, `c_diameter_um`, `growth_um`, `diameter_residual_um` | Growth is relative to the larger incoming median. A negative residual means the observed child is smaller than expected for a merger of two spheres. |
| Is the motion consistent? | `parent_separation_xy_um`, `center_error_xy_um`, `center_error_z_um`, `velocity_error_xy_um_per_frame` | Compare the incoming separation and the child's displacement and velocity differences from the volume-weighted prediction. Depth is often less precise than XY. |
| Did a parent reappear? | `a_alternate_id`, `a_alternate_lag_frames`, `a_alternate_distance` and the B equivalents | Inspect the suggested track at the contact frame plus the signed lag. A smaller distance indicates better agreement in position, diameter and motion. A blank means the search found no eligible start or the incoming motion could not be fitted. |

For example, a [merger-free synthetic recording](performance.md) produced a proposal at frame 2,885 in which track 5,175 ended near track 5,568. Both appeared in 10 of the preceding 14 frames. Their median diameters of 117.6 and 122.7 µm predict a 151.5 µm child. The observed 122.7 µm child has a residual of −28.8 µm. Track 6,144 starts at frame 2,899, just 34.5 µm in XY and 47.9 µm in depth from the extrapolated position of 5,175. **Check the images through frame 2,899 before accepting this proposal.** This example illustrates a failure mode in development scene 260747. Its IDs apply only to that reconstruction.

## How the measurements are calculated

The [implementation](../src/ra3d/contact_evidence.py) uses the original frame numbers, without filling gaps. A and B use observations from −29 through −4, and C uses +4 through +29. The columns `a_observations`, `b_observations` and `c_observations` report the actual counts. One observation suffices for a diameter, while fitting a line needs two. Empty windows leave missing measurements. The [robust line fits](../src/ra3d/extended_motion.py) extrapolate position to contact. Differences use the recorded pixel pitch and slice spacing, so a common depth origin cancels.

Assuming spherical drops and conservation of liquid volume, the expected diameter is `(dA³ + dB³)^(1/3)`. The residual is `dC − expected_diameter`. Incoming positions and velocities use weights proportional to the cubed diameters. Acceleration, segmentation errors, overlap and an incorrect contact time can all increase these differences.

The search considers new track IDs starting between −4 and +40 frames, excluding A, B and C. A track must have at least three observations in its first ten frames. A coarse search keeps starts within 700 µm in X, 1,500 µm in Y and 1,800 µm in Z of the parent's projected position at +18 frames. The final comparison uses the actual start time of each candidate. The search can miss fast particles outside that box.

For a signed lag `t`, compute the following distance for each alternative and report the smallest one. Distances and diameter differences are in µm and velocities in µm per frame.

```text
distance² = (ΔXY / (14 + 0.8 |t|))² + (ΔZ / (95 + 5 |t|))²
          + (Δdiameter / 9)² + (ΔvelocityXY / 3.5)² + (ΔvelocityZ / 65)²
```

The empirical scales reflect the simulated camera and frame rate. In a dense scene a different particle can be the nearest match. A large distance offers little support for a continuation, and missing observations can hide one entirely. Use these quantities to decide which frames to inspect. Estimating a false detection rate requires [a verified negative control](performance.md) or exhaustive labels.
