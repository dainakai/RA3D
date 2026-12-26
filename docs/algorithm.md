# How RA3D ranks possible collisions

RA3D looks for a track that ends near another track that continues. It tests several possible times and partners for each ending track, then ranks the most plausible events for review. A coalescence can produce this pattern, as can occlusion, fragmentation of a track or a particle leaving the observation volume. Events that never generate an eligible track pair cannot be recovered by the classifier.

The [triplet detector](triplets.md#how-the-model-works) offers a second search for a child observation even when the two incoming tracks both end. It can run on its own or contribute to a [combined ranking](triplets.md#combine-with-a-calibrated-run). The [motion verifier](triplet-motion.md#what-the-second-classifier-checks) compares competing lags and incoming and outgoing motion before suppressing duplicates.

This page describes the **published 3D recipe**. For inference without image reconstruction, see the [trajectory-only algorithm](trajectory-only.md#how-the-model-works). An [optional motion model](#optional-motion-reranking) can reorder the proposals after the last stage. For a worked example, see [the first run](getting-started.md). The [feature catalog](features.md) lists the model inputs in order. The [configuration](../src/ra3d/config/paper.json) sets the attention, event selection and correction parameters. A loaded model uses the recipe stored in its own `model.json`.

| Stage | Unit being scored | Output |
| --- | --- | --- |
| Geometric search | Ending trajectory, continuing trajectory, possible frame | Wide candidate pool |
| 24-feature classifier | One row in the wide pool | Shortlist for more expensive trajectory features |
| 77-feature classifier | One shortlisted row | Image reconstruction budget and structural ranking |
| Three 92-feature classifiers | One row in the final scoring set | Mean base score |
| Relation attention | Alternatives for the same ending trajectory | Revised candidate ranking within the scene |
| Event selection | Temporal groups and spatial neighbors | Distinct proposals for review |
| Four coordinate regressors | Each selected source row | Corrected event time and position |

## Measurement and smoothing

[HoloD3 and HoloD3-Linker](upstream.md) turn holograms into per-frame particle measurements and then trajectories. The original pipeline used minimum-intensity projections, YOLO detection and learned depth and diameter estimation. Changing the detector or the depth and diameter estimates can change links, track endpoints and the entire set of collision hypotheses. Record the upstream configuration alongside any performance comparison.

`ra3d smooth` fits a regularized linear or quadratic polynomial to each axial trajectory. A two-component Gaussian mixture gives less weight to large depth residuals. Expectation–maximization updates the fits, mixture fraction and variances using a fixed prior mean for the polynomial coefficients. The derivative of the fit supplies `vz`. The posterior probability of an axial outlier is `postOutProb`.

The [automatic search](../src/ra3d/smoothing.py) samples up to 512 length-stratified tracks of at least eight observations. It tries six regularization strengths from 10⁻⁸ to 1. Linear fits use α = 0 and quadratic fits use 0, 0.0001 and 0.01. Among converged fits within 1% of the best robust leave-one-out score (PRESS), it prefers the lower polynomial degree. Check the convergence state and settings in the smoothing JSON.

Each trial divides the elapsed frame count on each track by the longest span in the sample. This gives a time coordinate `t` with basis `[1, t]` or `[1, t, t²]`. For posterior outlier probability `p`, the observation weight is `(1 − p)/σ²_normal + p/σ²_outlier`. The solver sums the weighted basis products and weighted depth terms separately for each track, then adds the prior precision. The PRESS score uses residuals divided by one minus leverage, caps their absolute values at the weighted 99th percentile and computes a weighted root mean square. Observations with high `p` carry less weight in that score.

The [parallel search](performance.md#smooth-linked-trajectories) shares the time coordinates and basis within a degree. Its workers evaluate different regularization settings. Results and progress messages follow the original grid order, so a tie resolves the same way even when a later trial finishes first. The final fit recomputes the time scale on the entire recording.

XY positions and derivatives use a Savitzky–Golay filter with odd reflection at each endpoint, nominal window seven and order two. Short tracks use smaller windows. The XY filter assumes one sample per frame, while the Z fit uses actual frame numbers. Review the effect of gaps on velocity estimates before transferring the model.

## A candidate at a specific frame

The published pipeline constructs the wide pool and 24 screening features from **unsmoothed Linker output**. It then uses the corresponding smoothed trajectories for the added diameter and motion histories and the image windows. `ra3d infer` supports [both paired and single-table inputs](custom-data.md#choose-which-tracks-define-a-candidate). With only `--tracks`, that table serves both roles.

Let `e` be the last observed frame of a vanishing track V, `F` the maximum observed frame in the scene, and `f` a candidate frame. The [candidate generator](../src/ra3d/_core/batch_candidates.py) requires both tracks to have at least two observations and `e < F − 12`. This last rule makes it possible to search the full post-endpoint window. It also makes short, cropped recordings poor substitutes for a complete scene.

1. For every integer `f` from `e − 12` through `e + 12`, project V from its last position and velocity. Use `pV(f) = pV(e) + (f − e) vV(e)` even when `f` precedes the endpoint.
2. Search a spatial index for other tracks observed at `f`. A possible survivor S must start at or before `e` and end at least one frame after `e`. Use its observed position at `f`.
3. Compute the transverse distance `dXY`, absolute axial distance `dZ`, and radius sum `R = (DV + DS) / 2`. Use V's diameter at `e` and S's diameter at `f`. The effective margin is `sqrt(dXY² + (0.15 dZ)²) − R`. The smaller axial weight limits the influence of uncertain depth.
4. Keep the row if it passes both wide-pool tests below. Its raw event position is the centroid of the two positions weighted by `DV³` and `DS³`. The raw key is `(vanished_track_id, survivor_track_id, candidate_frame)`.

Distances and diameters in these tests are in µm. The *selected gate* is a subset of the wide pool.

| Test | Wide pool | Selected gate |
| --- | --- | --- |
| Ellipsoid | `(dXY/1500)² + (dZ/30000)² ≤ 1` | `(dXY/1200)² + (dZ/25000)² ≤ 1` |
| Effective margin | ≤ 2,000 | ≤ 1,200 and finite |

The boundary and vertical-catching diagnostics enter the classifier as features. For instance, a large boundary score can help the model distinguish a likely exit from a merger. The final-frame exclusion above applies before classification.

## Which candidates get images?

The [cascade](../src/ra3d/cascade.py) uses two different scores to allocate work.

1. Fit the 24-feature histogram gradient boosting (HGB) classifier on labeled selected-gate candidates. At inference, score the **entire wide pool**. Keep all gate members plus the highest-scoring 40% of rows outside the gate. Call the screening score `p24`.
2. Add diameter and motion histories and run the 77-feature classifier. Rank globally by `p77` alone for image acquisition. Reconstruct images for the top 25% of this shortlist.
3. Compute a structural score `s = sigmoid(0.25 logit(p24) + 0.75 logit(p77))`. For each vanishing track keep the 20 highest rows by `s`, including rows that received no image budget. The full model scores the **union** of this set and the image-acquired rows.

Fractional budgets round up. Screening and static ranking break score ties by earlier candidate frame, then lower vanished and survivor IDs. The image budget is a fraction of the static shortlist, so the fraction of image-enriched rows in the smaller final table can exceed 25%.

### What the image features measure

For each selected candidate, [image extraction](../src/ra3d/features.py) requests nine frames from `f − 10` through `f − 2`. A particle position may be linearly interpolated between observations on the same track. Interpolation stops at the track endpoints. If S begins by the start of the window, its position is preferred as the crop center when available. Otherwise the larger particle supplies the center when both are available. A lone available particle can supply the center. No center or a frame outside the acquisition means a skipped crop.

The paper pipeline registers the secondary image, performs 12 phase-retrieval iterations, pads the retrieved field to 2,048 pixels with its complex mean, and reuses the same Fourier transform for requests in a frame. It reconstructs at the **center particle's depth in that frame**. A 128 × 128 crop is normalized by its 1st and 99th percentiles and rounded to 8-bit intensity.

With [image prefetch](performance.md#overlap-image-reads-and-segmentation-with-cuda), a CPU worker decodes and calibrates the next requested pair while the current frame is reconstructed. For frames with multiple depths, a second worker measures one group of crops while the caller computes the next depth. Only one measurement job is pending at a time. All measurements for the frame finish before progress is reported or a checkpoint is saved. A failed read or measurement stops the run.

Dark pixels at or below 30 undergo 3 × 3 closing and 2 × 2 opening. Four-connected components smaller than six pixels are removed. For each track position, RA3D looks for a component at the rounded pixel or the nearest labeled pixel in an 11 × 11 neighborhood. The model uses counts and areas of components shared by both tracks. Persistent sharing before a proposed merger can indicate tracking fragmentation.

Rows with `image_enriched = 0` retain 11 missing raw measurements and four derived zeros. HGB can route missing inputs directly. For acquired rows, `rendered_pre_frames + skipped_pre_frames = 9`, including cases where every frame was skipped. The [completed-image extension](data.md#paper-features-versus-completed-image-features) changes the input distribution by filling the entire final scoring table.

## Learning from labeled events

Candidate training uses a different matching rule from final event evaluation. A candidate can match a true event within ±5 frames, 350 µm in XY and 15,000 µm in Z. Maximum one-to-one matching assigns anchors. Other compatible candidates can also support the same event.

The [identity check](../src/ra3d/_core/labels.py) looks up V at `e` and S at `f`. V must map to a parent and S to the other parent or the resulting child. When an event has any identity-consistent candidates, only those are positive for the tree models. Other compatible candidates for that event are excluded from classifier fitting. If no consistent identities are available, all spatial positives assigned to that event serve as fallback positives. Rows with no compatible event are negatives.

Each represented event receives equal total positive weight, divided among its selected candidates. Positive and negative classes receive equal total weight and the combined weights have mean one. The original event factors are stored in float32 before fitting in float64.

| HGB classifier setting | Published value |
| --- | --- |
| Objective | Binary log loss |
| Learning rate / maximum iterations | 0.045 / 350 |
| Maximum leaves / minimum samples per leaf | 31 / 20 |
| L2 regularization | 0.02 |
| Early stopping | scikit-learn 1.7.1 `auto`, internal 10% row split when enabled |
| Screening and static random state | 269723 |
| Full-feature ensemble random states | 269723, 269724, 269725 |

At inference, the three 92-feature classifiers produce a base score `b` equal to the arithmetic mean of their positive-class probabilities. The internal early-stopping split serves optimization only. The reported evaluation holds out entire scenes.

## How relation attention reranks alternatives

A high base score can occur at several neighboring frames or for several possible partners. The [relation network](../src/ra3d/_core/relation.py) scores each proposal in the context of these alternatives. It sees out-of-fold base scores during training so that its input scores come from models that excluded the scored scene.

First compute the [36 context features](features.md#relation-features) on all rows of the scoring table. Group candidates by vanishing track within each scene. Select up to 20 rows by **base score**, breaking ties by source order, then compute ten relative features from those selected members. This second top-20 selection serves attention. The earlier top 20 used the structural score to decide which rows reached the full model.

| Network step | Shape per set, excluding the batch dimension |
| --- | --- |
| Standardize 46 inputs using training statistics, mask unused slots | 20 × 46 |
| Linear 46 → 48, ReLU, linear 48 → 48 | 20 × 48 |
| Four-head self-attention with 12 dimensions per head, residual addition and layer normalization | 20 × 48 |
| Linear 48 → 96, ReLU, linear 96 → 48, residual addition and layer normalization | 20 × 48 |
| Concatenate each embedding, the masked set mean and the first (highest-base-score) embedding | 20 × 144 |
| Linear 144 → 48, ReLU, linear 48 → 1 | One logit per valid candidate |

The published network has 30,577 trainable parameters and no dropout. Its target is spatial compatibility, including compatible rows omitted from the identity-selected tree fit. Training uses weighted binary cross-entropy with logits. Within each scene the positive and negative classes are balanced and represented positive events carry equal total weight. Padding is excluded from attention keys, pooling, normalization statistics and loss. AdamW uses a learning rate of 0.0008, weight decay of 0.0001, 12 epochs, 192 sets per batch and seed 270901. Inference batches contain up to 512 sets.

Let `r` be the sigmoid of the relation logit. For candidates outside the attention set, `r = b`. The model blends them as `sigmoid(0.85 logit(b) + 0.15 logit(r))`. Both logit blends clip input probabilities to [10⁻⁹, 1 − 10⁻⁹]. The scene percentile `q` is the ascending one-based rank of the blend divided by the number of full-table rows, with average ranks for ties. This percentile is computed **before** event selection.

## From ranked rows to corrected proposals

1. **Group by pair and time.** For a fixed pair, start a new mode when consecutive candidate frames are more than ten frames apart. Frames 100, 110 and 121 form two modes. Keep the largest `q` in each mode, preferring the earlier frame in a tie.
2. **Cap alternatives.** Rank mode representatives for each vanishing track, starting at `k = 0`, and keep at most five.
3. **Suppress spatial duplicates.** Visit representatives in decreasing `q`. Drop a row if a previously accepted raw proposal is within ±2 frames, 250 µm in XY and 7,500 µm in Z. This check also applies across different pairs.
4. **Penalize lower-ranked alternatives.** Set `score = sigmoid(logit(q) − k)` with `q` clipped to [10⁻¹², 1 − 10⁻¹²]. The rank `k` was assigned before suppression. For example, `q = 0.9` gives about 0.90 for the first mode and 0.77 for the second. Higher scores mean earlier review within this scene. They do not give calibrated collision probabilities.
5. **Correct time and position.** Four independent HGB regressors predict truth minus raw value from the same 92 features. Add corrections clipped to ±5 frames, ±350 µm per transverse axis and ±15,000 µm in Z, then round corrected time to the nearest integer with ties to even. No reselection follows. `candidate_id` retains the raw frame.

The [regressors](../src/ra3d/training.py) use identity-selected positives with event-balanced weights, squared error, 150 iterations, learning rate 0.05, up to 31 leaves, minimum leaf size 30, L2 penalty 0.1 and disabled early stopping. See [event selection](../src/ra3d/_core/policy.py) and [coordinate correction](../src/ra3d/_core/residual.py).

## Optional motion reranking

The [motion model](../src/ra3d/rerank.py) revisits **selected, corrected proposals**. It asks whether the tracks before an encounter are consistent with the motion and size of the continuing particle afterward. It also compares each proposal with nearby alternatives, including those involving a different vanishing track. This stage uses existing smoothed tracks and requires no additional image reconstruction.

The model fits straight lines to observed coordinates and diameters in three windows around the **corrected event time**. It extrapolates both incoming paths and the outgoing path to that time. Under a same-density coalescence hypothesis, the incoming diameter cubes supply mass weights. Their weighted average position and velocity can be compared with the outgoing fit. Large residuals, insufficient observations and close competitors contribute evidence to the classifier. None of these tests independently rejects a proposal.

Training uses released out-of-fold proposals from the five development scenes. Maximum one-to-one matching in paper-score order assigns a positive label to a single proposal per matched truth event under the projected-XY protocol. Additional proposals for that event receive no positive credit unless matched to other events. This differs from the candidate-level labels, where multiple rows can share an event's positive weight.

A separate HGB classifier uses [60 inputs](features.md#motion-reranker-inputs), 180 iterations, learning rate 0.055, at most 15 leaves, at least 30 samples per leaf, L2 regularization 2 and seed 16, with early stopping disabled. Its positive-class output replaces `score` and determines the new `review_rank`. The original score is retained in `paper_score`.

**What can change?** A better order can increase AP and reduce the number of proposals reviewed to reach a target recall. The event IDs, corrected positions and times remain fixed, so the maximum achievable recall at the end of the queue is unchanged. Thresholds from the original percentile-based ranking need to be re-estimated for this model. See [performance and evaluation](performance.md).

### Optional second coordinate estimate

With both raw and smoothed tracks, [motion v2](image-context.md) can update contact time and XYZ before assigning new scores. It applies four additional regressors to 300 motion features, then checks contact geometry and competitors at that estimate. The resulting classifier uses 361 features. The source pair and frame stay fixed. See the [stage-by-stage comparison](image-context.md#development-evidence) for the separate effects of movement and ranking.

## Independent evaluation

Development uses five synthetic scenes (260740–260744). Terminal validation uses 260745, excluded from fitting and normalization. Nested development evaluation excludes both the outer evaluation scene and the context-scoring scene when training the corresponding base classifiers. The upstream scene-wise candidate tables remain fixed during this evaluation. Experimental review labels are excluded from all paper fits.

The [event evaluator](../src/ra3d/evaluation.py) sorts corrected proposals by score and includes equal scores together. At each threshold it finds a maximum one-to-one matching within each scene. The paper's projected-XY protocol uses ±5 frames and 350 µm in XY, without a Z or identity gate. Precision divides matched events by retained proposals. Recall divides them by **all truth events**, including ones with no candidate. AP sums the increases in recall weighted by the best precision attained at that recall or higher. See [reproduction and numerical verification](reproduction.md) for the published results and limitations.

### How one matching pass gives the entire curve

The [event matching code](../src/ra3d/event_neighbors.py) sorts truth frames in each recording and locates the inclusive time window for every proposal with two binary searches. It checks XY and depth in blocks of at most 262,144 time-compatible pairs. The accepted neighbors stay in memory. The block size limits temporary distance calculations, so memory still grows with the number of accepted pairs. At equal normalized distance, the earlier truth row comes first.

Suppose a high-scoring proposal can match either A or B, and the next proposal can match only A. The matcher can move the first assignment from A to B and give A to the second proposal. Both proposals now count. Each successful search adds one match and keeps every previously matched proposal matched. This lets the evaluator mark successful proposals after one pass through the scene. It then pools all proposals by score, including those with no neighbors, and accumulates the marks at the end of each tied group.

An individual assignment can change when the review budget grows. The [paired detector comparison](choose-detector.md#which-mergers-did-the-new-model-find) recomputes the assignment at the chosen cutoff before comparing event IDs. See [evaluation and training timings](performance.md#time-to-score-a-ranked-list).
