# Local visual review

The review app runs entirely on your computer, inspired by the candidate queue and human labeling workflow of CollisionGifServer. It requires no Cloudflare deployment, storage bucket, remote database, CDN or external JavaScript.

## Start a review

```bash
ra3d review --run runs/my-scene --device cuda:0
```

Or provide the inputs explicitly:

```bash
ra3d review --predictions predictions.parquet --tracks tracks.parquet \
  --acquisition acquisition.yaml --workspace runs/review --port 8765
```

Open `http://127.0.0.1:8765` (or `http://localhost:8765`). Use `--port` if another local service occupies that port. The server binds only to loopback. For a remote GPU workstation, forward the port over SSH and open the forwarded localhost address. The review app is a local research tool, not a public multi-user server.

An acquisition manifest is optional for trajectory-only review. Supply it to reconstruct movies. The `demo` download includes a 35-frame example from the released synthetic validation scene.

## Inspect and annotate

1. Select a candidate in the score-ordered queue. The header shows corrected event time and original candidate time separately.
2. For a track pair, inspect the vanished track A and surviving track B. For a triplet, inspect both incoming tracks A and B and the child C. A continuing track can change roles. Drag the 3D view to rotate, or select XY/XZ/YZ. Use the slider or Play button to move through observed frames. Axes are scaled independently to fit the local event window; they are labeled with their numeric ranges.
3. Select **Build event movie**. The app reconstructs a 160-pixel crop from −10 through +20 raw-candidate frames, displays it at 480 pixels, and caches the GIF. The yellow border marks the original pair frame or the measured child frame. The triplet window expands if needed to include both parent observations. Camera images and reconstruction geometry come from the acquisition manifest.
4. Add a note and choose **Collision**, **Noncollision**, or **Ambiguous**. Keyboard shortcuts are 1, 2, and 3 when focus is outside the note field. Enable “Next after saving” to advance through the queue.
5. Filter by review status or export saved labels from the top-right link.

“Ambiguous” records insufficient evidence. A ranking score is not a calibrated probability, and a visually selected sample does not establish recall across an entire recording.

If one of the incoming particles seems to disappear, [inspect the raw observations](contact-evidence.md) for possible continuation under another ID. Match the row by `candidate_id`. The inspection also counts simultaneous parent observations and compares the measured child diameter with the diameter expected after a merger.

## Check the observed frame against the estimated frame

The [v4 detector](triplet-offsets.md#read-the-output) can assign contact to a different frame from the measured child. The queue shows the estimated contact frame. The header names the parent and child observation frames and the estimated contact if it differs. The slider starts at the observed child. For example, an estimate of 101 and a child at 103 means that the reviewer can inspect the actual observation at 103 and then move back two frames. The CSV export retains both `candidate_frame` and `child_frame`.

When the [onset classifier](triplet-onset.md#inspect-a-revised-contact) moves contact later, compare `prior_contact_frame` and `candidate_frame` in the CSV. Check the slider at both estimates. The observed track ID may still belong to an incoming droplet at the earlier frame.

## Review likely particle identities

The [v5 model](triplet-offsets.md#check-the-observed-particle-identities) keeps separate scores for the collision and for the identity of the two observed parents and child. With the default score column, two extra controls appear above the queue.

1. Enter a value in **Minimum collision score** and press Enter to restrict the queue to scores at or above that value. Clear the field to remove the cutoff.
2. Choose **Triplet identity score** under **Order by**. The queue lists the strongest identity evidence first. Only rows with a triplet score for identity appear. The candidate number still refers to the original collision rank.
3. Use **Show** to filter this list by review status. Choose **Collision score** again to return to the original ordering. The cutoff applies to either view.

For a combined run, a supporting triplet can supply an identity score while the trajectories still display the original pair. Read the triplet IDs and observation times in the exported CSV. Rows without triplet support remain visible in collision order and have an empty `identity_score` field. Export includes all saved assessments in this workspace, including those outside the current filter. Changing the order preserves saved assessments.

Use collision order for locating events. Use identity order when the task is to find observations suitable for checking which particles merged. A high identity score alone does not establish a physical association.

The [identity audit](identity-review.md) shows how to compare both orders on labeled recordings and how to count observations with missing labels.

## Compare a later child observation

When a track keeps the same ID through contact, the first point assigned to the child can still show a parent. [Request a later observation](identity-review.md#find-a-later-observation-of-the-child) with `--suggest-identities` on a v5 or v6 run. Supply the same raw tracks to the reviewer.

```bash
ra3d review --predictions runs/42/later/predictions.parquet \
  --tracks runs/42/link/trajectory3d.parquet --workspace runs/42/later-review
```

1. Check **Only with a later child** to see candidates that have another observation. This filter works with both queue orders, the minimum collision score and review status. The candidate numbers keep their original collision ranks.
2. Select **Later child** under **Observations**. The trajectory panel shows the suggested parents and child. The slider moves to the later child frame. Compare the frame numbers, IDs and identity score with **Original**. The event estimate and collision score stay fixed. On a trajectory pair supported by a triplet, the original view shows the pair and the later view shows three tracks.
3. If you supplied an acquisition, build a movie for either view. Each movie uses the selected tracks and its own marked frame. The app caches them separately. Changing views preserves your draft note. Moving to another candidate starts in **Original**.

For example, on [recording 260740](identity-review.md#find-a-later-observation-of-the-child), the child frame changes from 1017 to 1019 while the estimated contact stays at 1017. The suggested track ID can be the same as the original one. Check the particle identities against the observations even when the suggested identity score is higher.

Both views share one label and one note for the collision. Record which observation you found convincing in the note. The CSV includes both sets of observation IDs and frames, plus `identity_score` and `suggested_identity_score`. A blank suggestion means no eligible alternative met the score margin. Runs without suggestions omit the comparison controls.

### Try a case where a track changes identity

Use the same model as the [two-merger demo](triplet-demo.md). The following variant hides the smaller parent for the last two frames before the first contact. It adds 1.5 pixels to the last diameter measurement of the larger parent, hides the first child observation and gives the child the larger parent's track ID. The physical merger still occurs at frame 36.

§§§bash
python examples/make_triplet_demo.py --overlap --output runs/overlap
ra3d infer-triplets --model models/contact-delayed --scene-id 42 \
  --tracks runs/overlap/tracks.csv --blend-velocity --suggest-identities \
  --measurement-first-plane-um 74900 --event-origin-um 74900 \
  --pixel-pitch-um 10 --slice-spacing-um 100 --fps 4000 --image-size-px 1024 \
  --cpu-threads 2 --output runs/overlap/detected
ra3d review --predictions runs/overlap/detected/predictions.parquet \
  --tracks runs/overlap/tracks.csv --workspace runs/overlap/review
```

With the development v6 fit, the first candidate has collision score 0.98579 and estimated frame 36 in both views. **Original** shows track 12 at frame 35, when it still belongs to a parent. **Later child** shows track 12 at frame 37, after contact. The identity score changes from 0.47715 to 0.82188. The parent observations move from frame 32 to 30. This constructed example illustrates the controls. A different fit may select different frames or offer no alternative.

## Storage and reuse

The workspace contains `reviews.sqlite3` and cached `media/*.gif`. SQLite stores the current label/note and append-only revision history. Back up the workspace directory to preserve decisions. The server checks that the same workspace is not reused with different prediction contents.

The CSV export contains `candidate_id`, track pair, raw candidate frame, corrected frame, score, label, note and timestamp. Join on `candidate_id` or the raw candidate key; corrected frame alone is not stable identity. Export includes reviewed candidates only. It can support annotation and a separate active-learning design, but `prepare-training` requires exhaustive scene-level event truth rather than assuming unreviewed candidates are negative.

All page assets are packaged locally. Requests use a local session and CSRF token. Media paths use a hash of the candidate ID and, for later views, the selected observation keys. No review labels leave your computer through the app.
