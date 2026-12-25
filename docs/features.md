# Feature catalog

The 3D model processes one scene at a time. A candidate is identified by the ordered pair of observed tracks and its proposed frame. The 24-, 77- and 92-feature classifiers each take a different subset of the columns below. Relation attention uses a separate 46-dimensional input. See [how the stages fit together](algorithm.md).

## Selecting the right columns

Use the exported lists from [`ra3d.config`](../src/ra3d/config.py). In particular, the last three trajectory-only features occur **after** the first image features in the full-model order. Taking the first 77 columns would give the wrong inputs.

| Feature list | One-based indices in the table below | Count |
| --- | --- | ---: |
| `STAGE1_FEATURES` | 1–24 | 24 |
| `STATIC_FEATURES` | 1–74, 89, 90, 92 | 77 |
| `IMAGE_FEATURES` | 75–88, 91 | 15 |
| `ENHANCED_FEATURES` | 1–92 | 92 |

To check a nonempty `ra3d predict` input, run this from a source checkout. Replace the fixture path with your own single-scene file. The geometry and three additional fields support grouping, ranking and provenance. Training labels are unnecessary at prediction time.

```python
from ra3d.config import ENHANCED_FEATURES, KEY_COLUMNS
from ra3d.features import validate_candidates
from ra3d.io import read_table, require_columns

table = read_table("tests/fixtures/paper_candidates.parquet")
validate_candidates(table)
require_columns(table, ENHANCED_FEATURES)
require_columns(table, ["vanished_end_frame", "structural_score", "image_enriched"], finite=True)
print(table[KEY_COLUMNS].head())
print(table[ENHANCED_FEATURES].shape)  # (8, 92) for the fixture
```

A successful schema check cannot verify image calibration, the candidate-selection policy or the provenance of a score. Preserve the unfiltered scoring set and row order for reproducible context, percentiles and ties.

## Which observations enter a feature?

Let `e` denote the vanishing track's last observed frame and `f` the proposed event frame. They can differ by up to 12 frames. All window endpoints below are inclusive. In the [paired-track workflow](custom-data.md#choose-which-tracks-define-a-candidate), the first two rows of this table use the unsmoothed geometry tracks. The remaining rows use the matching smoothed tracks.

| Quantity | Observation rule |
| --- | --- |
| Candidate separation and diameter | Project the vanishing endpoint to `f` and keep its diameter at `e`. Use the survivor observed at `f`. |
| Survivor change (15–17) | Compare medians over `e − 8 … e − 2` and `e + 2 … e + 8`, using each velocity component separately. |
| Pre-event diameter | Up to ten **observations** per track through `f − 2`, extending further back when observations are missing. |
| Post-event diameter | First twenty available survivor observations from `f + 1` onward. |
| Motion history | Both tracks must be observed in the same frame in `f − 10 … f − 1`. Slopes use actual frame spacing. |
| Image evidence | Request `f − 10 … f − 2`, with interpolation allowed only between observations of the same track. |

For example, if `e = 100` and `f = 103`, the short survivor-change windows cover 92–98 and 102–108. Motion uses co-observations in 93–102, while image reconstruction requests 93–101. These differences matter when a track ends several frames before the proposed merger.

For spherical droplets, volume conservation gives the reference diameter `Dexpected = (DV³ + DS³)^(1/3)` using both pre-event medians. When only one pre-event median is available, the large and small summaries both take that value. The expected diameter and its residuals remain missing. The 400 µm and 6,000 µm scales in columns 22–24 define classifier inputs. The [actual search and selected-gate radii](algorithm.md#a-candidate-at-a-specific-frame) are larger.

## Full classifier order

| Full index | Column | Stage | Definition |
| ---: | --- | --- | --- |
| 1 | `time_offset_frame` | Screening + static + full | Candidate frame minus vanished-track endpoint frame. |
| 2 | `xy_dist_um` | Screening + static + full | XY separation of the candidate particle positions. |
| 3 | `z_dist_um` | Screening + static + full | Absolute Z separation. |
| 4 | `closest_distance_um` | Screening + static + full | Euclidean separation at the proposed frame, with full Z weight. |
| 5 | `effective_distance_um` | Screening + static + full | sqrt(XY separation squared + (0.15 * Z separation) squared). |
| 6 | `radius_sum_um` | Screening + static + full | Sum of the two particle radii. |
| 7 | `distance_margin_um` | Screening + static + full | Euclidean separation minus the radius sum. |
| 8 | `effective_margin_um` | Screening + static + full | Effective separation minus the radius sum. |
| 9 | `vanished_diameter_um` | Screening + static + full | Vanishing-particle diameter used at candidate generation. |
| 10 | `survivor_diameter_um` | Screening + static + full | Surviving-particle diameter used at candidate generation. |
| 11 | `closing_speed_um_frame` | Screening + static + full | Negative dot product of the 3D displacement and relative velocity divided by the displacement magnitude. Positive means closing. |
| 12 | `post_survival_frames` | Screening + static + full | Survivor duration after the vanished endpoint. |
| 13 | `pre_overlap_frames` | Screening + static + full | Endpoint frame minus the later first frame. Gaps still contribute to this span. |
| 14 | `boundary_exit_score` | Screening + static + full | Endpoint proximity to the XY and Z limits, clipped to [0, 1]. The historical Z limit uses image_size_px. |
| 15 | `survivor_change_score` | Screening + static + full | min(max(Δdiameter, 0)/2, 1) + 0.5 × min(Δspeed/2, 1), omitting unavailable terms. |
| 16 | `survivor_delta_diameter_px` | Screening + static + full | Post minus pre survivor diameter in the short change window. |
| 17 | `survivor_delta_speed_px_frame` | Screening + static + full | Norm of the componentwise pre/post velocity change in legacy coordinate units. |
| 18 | `vertical_y_gap_um` | Screening + static + full | Survivor y minus projected vanishing y, positive downward. |
| 19 | `vertical_closing_um_frame` | Screening + static + full | Relative vertical velocity toward catching. |
| 20 | `vertical_time_to_catch_frame` | Screening + static + full | Absolute y gap divided by vertical closing speed. Undefined catch times become missing at classifier input. |
| 21 | `vertical_penalty` | Screening + static + full | Catching time divided by 16 frames, capped at 1. Set to 1 if no catch is predicted. |
| 22 | `xy_gate_ratio_400` | Screening + static + full | XY separation / 400 µm. |
| 23 | `z_gate_ratio_6000` | Screening + static + full | Z separation / 6,000 µm. |
| 24 | `xy_z_gate_value_400_6000` | Screening + static + full | Squared XY/400 and Z/6,000 ratios, summed. |
| 25 | `pre_diameter_vanished_um` | Static + full | Median of up to ten valid vanishing-track observations at or before f−2. |
| 26 | `pre_diameter_survivor_um` | Static + full | Median of up to ten valid survivor observations at or before f−2. |
| 27 | `pre_diameter_large_um` | Static + full | Larger of the two available pre-event median diameters. |
| 28 | `pre_diameter_small_um` | Static + full | Smaller of the two available pre-event median diameters. |
| 29 | `post_diameter_um` | Static + full | Median of up to twenty valid survivor observations after f. |
| 30 | `pre_diameter_vanished_n` | Static + full | Number of valid observations in the vanished pre-event diameter estimate. |
| 31 | `pre_diameter_survivor_n` | Static + full | Number of valid observations in the survivor pre-event diameter estimate. |
| 32 | `post_diameter_n` | Static + full | Number of valid observations in the post-event diameter estimate. |
| 33 | `post_over_large` | Static + full | Post-event diameter / larger pre-event diameter. |
| 34 | `post_over_expected` | Static + full | Post-event diameter / expected merged diameter. |
| 35 | `post_minus_large` | Static + full | Post-event diameter minus larger pre-event diameter (µm). |
| 36 | `post_minus_expected` | Static + full | Post-event diameter minus expected merged diameter (µm). |
| 37 | `volume_resid_frac` | Static + full | Absolute fractional difference between expected and observed post-event volume. |
| 38 | `signed_volume_resid_frac` | Static + full | (Expected diameter cubed − post diameter cubed) / expected diameter cubed. |
| 39 | `small_large_ratio` | Static + full | Smaller / larger pre-event median diameter. |
| 40 | `expected_growth_um` | Static + full | Expected merged diameter minus larger pre-event diameter. |
| 41 | `growth_fraction_of_expected` | Static + full | Observed diameter growth / expected growth. NaN when the denominator is near zero. |
| 42 | `pre_n_min` | Static + full | Minimum of the two pre-event diameter observation counts. |
| 43 | `pre_kin_both_count` | Static + full | Number of simultaneously observed trajectory points in f−10 through f−1. |
| 44 | `pre_kin_span_frames` | Static + full | Last minus first simultaneously observed pre-event frame. |
| 45 | `pre_eff_first_um` | Static + full | First effective separation in the simultaneous pre-event history. |
| 46 | `pre_eff_last_um` | Static + full | Last effective separation in the simultaneous pre-event history. |
| 47 | `pre_eff_min_um` | Static + full | Minimum effective separation in the simultaneous pre-event history. |
| 48 | `pre_eff_max_um` | Static + full | Maximum effective separation in the simultaneous pre-event history. |
| 49 | `pre_eff_last_minus_first_um` | Static + full | Last minus first effective separation in the simultaneous pre-event history. |
| 50 | `pre_eff_slope_um_frame` | Static + full | Least-squares slope of effective separation in the simultaneous pre-event history. |
| 51 | `pre_eff_tail_slope_um_frame` | Static + full | Least-squares slope over up to the last four points of effective separation in the simultaneous pre-event history. |
| 52 | `pre_eff_increase_fraction` | Static + full | Fraction of positive consecutive differences in effective separation in the simultaneous pre-event history. |
| 53 | `pre_eff_tail_increase_fraction` | Static + full | Fraction of positive consecutive differences over up to the last four points in effective separation in the simultaneous pre-event history. |
| 54 | `pre_eff_event_minus_last_um` | Static + full | Candidate value minus last value of effective separation in the simultaneous pre-event history. |
| 55 | `pre_eff_event_minus_min_um` | Static + full | Candidate value minus minimum of effective separation in the simultaneous pre-event history. |
| 56 | `pre_xy_first_um` | Static + full | First XY separation in the simultaneous pre-event history. |
| 57 | `pre_xy_last_um` | Static + full | Last XY separation in the simultaneous pre-event history. |
| 58 | `pre_xy_min_um` | Static + full | Minimum XY separation in the simultaneous pre-event history. |
| 59 | `pre_xy_max_um` | Static + full | Maximum XY separation in the simultaneous pre-event history. |
| 60 | `pre_xy_last_minus_first_um` | Static + full | Last minus first XY separation in the simultaneous pre-event history. |
| 61 | `pre_xy_slope_um_frame` | Static + full | Least-squares slope of XY separation in the simultaneous pre-event history. |
| 62 | `pre_xy_tail_slope_um_frame` | Static + full | Least-squares slope over up to the last four points of XY separation in the simultaneous pre-event history. |
| 63 | `pre_xy_increase_fraction` | Static + full | Fraction of positive consecutive differences in XY separation in the simultaneous pre-event history. |
| 64 | `pre_xy_tail_increase_fraction` | Static + full | Fraction of positive consecutive differences over up to the last four points in XY separation in the simultaneous pre-event history. |
| 65 | `pre_xy_event_minus_last_um` | Static + full | Candidate value minus last value of XY separation in the simultaneous pre-event history. |
| 66 | `pre_xy_event_minus_min_um` | Static + full | Candidate value minus minimum of XY separation in the simultaneous pre-event history. |
| 67 | `pre_z_first_um` | Static + full | First absolute Z separation in the simultaneous pre-event history. |
| 68 | `pre_z_last_um` | Static + full | Last absolute Z separation in the simultaneous pre-event history. |
| 69 | `pre_z_last_minus_first_um` | Static + full | Last minus first absolute Z separation in the simultaneous pre-event history. |
| 70 | `pre_z_slope_um_frame` | Static + full | Least-squares slope of absolute Z separation in the simultaneous pre-event history. |
| 71 | `pre_closing_eff_last_um_frame` | Static + full | Last observed effective-distance closing speed. |
| 72 | `pre_closing_xy_last_um_frame` | Static + full | Last observed XY closing speed. |
| 73 | `pre_closing_eff_median_um_frame` | Static + full | Median observed effective-distance closing speed. |
| 74 | `pre_closing_xy_median_um_frame` | Static + full | Median observed XY closing speed. |
| 75 | `rendered_pre_frames` | Image + full | Number of reconstructed pre-event crops in f−10 through f−2. |
| 76 | `skipped_pre_frames` | Image + full | Number of requested pre-event frames unavailable to the crop construction. |
| 77 | `pre_same_interp_count` | Image + full | Count of frames with both interpolated track positions associated with one component. |
| 78 | `pre_same_interp_fraction` | Image + full | Interpolated common-component count / rendered frame count, or zero when none rendered. |
| 79 | `pre_same_observed_count` | Image + full | Common-component count using actual observed points. |
| 80 | `pre_alternating_same_count` | Image + full | Common-component count with interpolated positions when exactly one of the two tracks has an observed point. |
| 81 | `same_component_area_median_px` | Image + full | Median pixel area of associated common components, or zero. |
| 82 | `same_component_score` | Image + full | Same value as pre_same_interp_fraction. Retained for the frozen schema. |
| 83 | `fragment_pre_full_v1` | Image + full | Interpolated common-component count ≥9, duplicated by same_ge9. |
| 84 | `fragment_pre8_v1` | Image + full | Interpolated common-component count ≥8, duplicated by same_ge8. |
| 85 | `fragment_pre7_v1` | Image + full | Interpolated common-component count ≥7, duplicated by same_ge7. |
| 86 | `same_ge7` | Image + full | Interpolated common-component count ≥7. |
| 87 | `same_ge8` | Image + full | Interpolated common-component count ≥8. |
| 88 | `same_ge9` | Image + full | Interpolated common-component count ≥9. |
| 89 | `diameter_under_0p725` | Static + full | Post/expected <0.725, at least eight post observations, and small/large ≥0.4. |
| 90 | `diameter_under_0p90` | Static + full | Post/expected <0.90, at least three post observations, and small/large ≥0.4. |
| 91 | `same7_and_diameter_under_0p90` | Image + full | Both same_ge7 and diameter_under_0p90. |
| 92 | `moving_apart_xy_rule` | Static + full | At least five paired pre-points, XY slope ≥5 µm/frame, XY growth ≥20 µm and increase fraction ≥0.75. |

## Missing measurements and image budgets

The HGB [input builder](../src/ra3d/_core/features.py) converts infinities to NaN. Slopes and fractions of increasing intervals need at least two simultaneous observations. Even long tracks can have `pre_kin_both_count = 0` when their observations do not overlap in the pre-event window.

| Case in `paper92` | `image_enriched` | Raw columns 75–85 | Derived columns 86–88 and 91 |
| --- | ---: | --- | --- |
| No image budget for this candidate | 0 | NaN | 0 |
| Budget assigned, no valid center or acquisition frames | 1 | Zero rendered, nine skipped, other values zero | 0 |
| At least one crop measured | 1 | Rendered and skipped sum to nine. The common-component fraction uses rendered crops as its denominator. | Computed from counts and diameter rule |

`image_enriched` records the budget decision. For instance, a zero common-component count is meaningful only with the number of crops that were actually rendered. See [the extraction code](../src/ra3d/features.py), [batched trajectory features](../src/ra3d/_core/batch_features.py) and the reference formulas for [diameter](../src/ra3d/_core/feature_primitives.py) and [kinematics](../src/ra3d/_core/kinematics.py).

## Relation features

The first 36 values summarize each candidate among **all rows in the full scoring table for one scene**. The score used in these summaries is the mean output of the three 92-feature classifiers. For training it comes from models fitted on other scenes. The last ten values compare a candidate with the selected members of its vanishing-track set, which contains at most 20 rows.

| Position | Inputs in order |
| --- | --- |
| 1–5 | Base score, its scene percentile, structural score, image-enrichment flag and frame offset from the vanished endpoint |
| 6–14 | Statistics over candidates sharing the vanishing track |
| 15–23 | The same statistics over candidates sharing the survivor |
| 24–32 | The same statistics over candidates sharing the ordered track pair |
| 33–36 | `log(1 + number of distinct partners)` for the vanishing track and survivor respectively, then image-enriched fractions for the two groups |
| 37–40 | Frame, x, y and z minus the corresponding values of the member with the highest base score |
| 41–44 | Frame, x, y and z minus their means within the selected set |
| 45–46 | Same survivor as the top member (0 or 1) and fraction of selected members sharing this candidate's survivor |

Each nine-value group block contains the maximum score, second score, mean of the top three or fewer scores, overall mean, sample standard deviation, `log(1 + row count)`, zero-based rank, maximum minus current score, and maximum minus minimum candidate frame. A singleton uses its own score for the second score and zero for the standard deviation. Equal scores in these group ranks use earlier frames first, then input order. Attention set selection breaks equal base scores by input order.

The [context builder](../src/ra3d/_core/context.py) defines the 36 columns. The [relation model](../src/ra3d/_core/relation.py) defines the remaining ten. It maps NaN context entries to zero and infinities to ±10⁶ before standardization. Training means and population standard deviations use valid set members only. A standard deviation at or below 10⁻⁶ is replaced by one. Padded slots are zeroed after normalization.

The separate [2D model](baseline2d.md) uses [49 tree inputs](../src/ra3d/_core/two_d_common.py) and [33 context plus eight relative inputs](../src/ra3d/_core/two_d_relation.py). It requires its own weights and normalization statistics.

## Motion reranker inputs

The [optional event model](algorithm.md#optional-motion-reranking) uses its own ordered feature list, saved in `reranker.json`. It takes the complete set of corrected proposals for one scene and the same smoothed tracks used for inference. It computes 60 inputs without using the truth table. Positions and diameters use µm, time uses frames and velocities use µm/frame.

Let `t` be the **corrected** frame. Fit separate straight lines for each position component and diameter using actual observation times. Window A covers the vanishing track at offsets −16 through −3. Window B covers the survivor at the same offsets. Window C covers the survivor at +3 through +16. All endpoints are inclusive. The fitted intercepts at `t` estimate positions, slopes estimate velocities, and the mean diameters in the three windows are `DA`, `DB` and `DC`.

| Position | Inputs in order |
| --- | --- |
| 1–4 | Paper score, zero-based mode rank, pre-penalty percentile, gap below the best paper score for this vanishing track |
| 5–8 | Best competing score and own score minus that score, for two neighborhoods in corrected time and XY. The first uses ±5 frames and 350 µm, the second ±8.75 frames and 612.5 µm. The competitor score defaults to zero. |
| 9–17, 18–26, 27–35 | Nine values each for A, B and C. Observation count, closest absolute time offset, mean diameter, diameter slope, root mean square residuals for diameter, XY and Z, transverse speed and signed Z velocity. |
| 36–47 | XY magnitude and absolute Z difference for A−B, B−C and A−C positions, then the same three comparisons for velocities |
| 48–51 | XY and absolute Z errors between the volume-weighted incoming centroid and C, then between the predicted and observed outgoing velocity |
| 52–53 | Centroid and velocity errors in XY relative to the better individual incoming path. Denominators add 2 µm and 0.5 µm/frame, respectively. |
| 54–56 | `DC − DB`, `(DA³ + DB³)^(1/3) − DC` and the absolute value of the latter |
| 57–60 | Incoming 3D separation minus the radius sum at `t`, time offset of closest approach under constant relative velocity, corresponding separation and cosine alignment of the survivor velocity change with the incoming relative velocity |

Each window contains up to 14 observations. Missing frames contribute no synthetic samples. The gap feature is 100 for an empty window. A slope requires two observations and a root mean square residual requires three. Missing fitted quantities propagate as NaN. These rules let a short trajectory contribute available evidence without fabricating a velocity.
