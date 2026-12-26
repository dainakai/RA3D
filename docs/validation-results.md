# How many mergers can a reviewer find?

On a new synthetic recording with **2,000 prescribed mergers**, the ranked triplet detector located **1,930** in the first 2,000 proposals. Combining it with a trajectory detector raised the count to **1,944**. At the smaller limit of 1,800 proposals both methods located 1,798. The extra work helped mainly near the end of the longer list.

[Use the detectors](choose-detector.md#which-output-should-i-review) · [Compare HoloD3 settings](validation-inputs.md) · [Check the protocol](validation-protocol.md) · [Read all results](#read-the-results-without-downloading-images)

## What counted as a match?

On each recording we matched proposed contacts to the simulated mergers, allowing **two frames, 100 µm in XY and 500 µm in depth**. We maximized the number of one-to-one matches. A second proposal for the same merger cannot earn a second match. We retained complete groups of equal scores. All lists in this evaluation filled their specified budgets exactly.

The reported counts use this strict 3D rule unless marked *projected*. The projected rule allows five frames and 350 µm in XY and ignores depth. Average precision (AP) uses the precision envelope over the whole ranking. At a review limit equal to the number of true mergers, recall and precision coincide. At other limits we report the number of reviews and matches separately.

The [plan and weight hashes](validation-plan.json) were fixed before evaluation. The detector training recordings were 260740–260744. We evaluated five different recordings, each 6,000 paired frames at 4,000 frames/s. All use synthetic images and prescribed mergers. The results apply to this simulator, acquisition geometry and mixture of collisions. A separate labeled experiment is needed to estimate performance on laboratory recordings.

## A new draw with 2,000 mergers

Recording **260746** contains 200 in-volume particles per frame. All methods received the same updated HoloD3 measurements, with rim correction, split repair and first plane at 74,900 µm. The image methods also reconstructed collision crops. We converted the two historical image models' final depths to the common event origin. This tests the released detector on changed measurements. For its original inputs and scoring, see [paper reproduction](reproduction.md).

| Detector | Strict matches in 1,800 reviews | In 2,000 | Projected in 2,000 | Strict AP |
| --- | ---: | ---: | ---: | ---: |
| Released image model, depth aligned | 1,430 | 1,445 | 1,742 | 0.70779 |
| Refit image model with timing and XY projection | 1,653 | 1,687 | 1,878 | 0.84934 |
| Trajectory v6 with training ranks | 1,624 | 1,654 | 1,868 | 0.83166 |
| Triplets v6 as fitted | 1,797 | 1,922 | 1,942 | 0.97105 |
| Triplets with velocity and onset correction | 1,798 | 1,927 | 1,943 | 0.97526 |
| **Ranked triplets** | **1,798** | **1,930** | **1,946** | **0.97551** |
| **Combined detectors** | **1,798** | **1,944** | **1,962** | **0.97722** |
| Combined, keep both positions | 1,798 | 1,940 | 1,958 | 0.98461 |
| Ranked triplets with proposal rescoring | 1,797 | 1,927 | 1,942 | 0.97617 |
| Keep both positions with proposal rescoring | 1,797 | 1,939 | 1,957 | 0.98403 |

**Ranked triplets** use the [v6 verifier](triplet-delays.md), [velocity blending](velocity-blend.md), [contact onset correction](triplet-onset.md) and [lower priority for duplicates](triplet-duplicates.md). The **combined detectors** pair the trajectory model using [training ranks](trajectory-only.md#use-training-ranks-when-collisions-are-rare) with triplets before standalone duplicate ranking. The trajectory weight is 0.2. These two runs were the main choices in the plan.

At 2,000 reviews, ranked triplets gained 12 mergers and lost four relative to unadjusted v6. The combination gained 20 and lost six relative to ranked triplets. Retaining [both positions](alternative-positions.md) made 1,978 mergers reachable when considering every proposal, versus 1,957 for the ordinary combination. It also expanded the list from 30,296 to 35,578 proposals. Its higher AP came with four fewer matches in the first 2,000 reviews.

**What if I use a score cutoff?** At the predefined cutoffs, ranked triplets and the ordinary combination each returned 1,817 proposals with 1,815 matches, two unmatched reviews and 185 missed mergers. The actual review volume depends on the recording. If its true merger count is unknown, choose a limit from available review time and check the threshold on separate labeled data.

## Reprocessing the published images

Recording **260745** is the already published terminal recording. Its historical results were known. We repeated particle measurement and collision inference on the same images and report it separately from the new draw. The [first-plane comparison](validation-inputs.md) keeps the collision model fixed and changes only the input pipeline and calibration.

| Detector on updated tracks | Strict matches in 1,800 reviews | In 2,000 | Strict AP |
| --- | ---: | ---: | ---: |
| Released image model, depth aligned | 1,436 | 1,456 | 0.70834 |
| Refit image model with timing and XY projection | 1,653 | 1,689 | 0.85242 |
| Trajectory v6 with training ranks | 1,647 | 1,680 | 0.84731 |
| Triplets v6 as fitted | 1,798 | 1,917 | 0.96898 |
| Ranked triplets | 1,798 | 1,922 | 0.97152 |
| Combined detectors | 1,797 | 1,942 | 0.97700 |
| Combined, keep both positions | 1,798 | 1,944 | 0.98465 |
| Ranked triplets with proposal rescoring | 1,799 | 1,927 | 0.97356 |
| Keep both positions with proposal rescoring | 1,798 | 1,943 | 0.98538 |

Ranked triplets gained ten and lost five compared with unadjusted v6. The combination gained 23 and lost three compared with ranked triplets. Proposal rescoring gained five matches over the ranked detector here and lost three in 260746. Check the [sensitivity to diameter noise](triplet-rescorer.md) before using it on a new instrument.

## When only 100 mergers occur

Each row pair represents one additional recording with 100 prescribed mergers. A fixed limit of 100 reviews and a fixed score cutoff can give quite different workloads. For ranked triplets the cutoff was 0.93680625 and for the combination it was 0.96801763, rounded here for readability. The [plan](validation-plan.json) gives the full precision.

| Recording | Particles per frame | Detector | Matches in 90 reviews | In 100 | Reviews at cutoff | Matches at cutoff | Misses at cutoff |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 260756 | 100 | Ranked triplets | 89 | 91 | 92 | 91 | 9 |
| 260756 | 100 | Combined | 89 | 94 | 91 | 90 | 10 |
| 260749 | 200 | Ranked triplets | 89 | 92 | 88 | 88 | 12 |
| 260749 | 200 | Combined | 90 | 94 | 89 | 89 | 11 |
| 260753 | 300 | Ranked triplets | 85 | 90 | 86 | 82 | 18 |
| 260753 | 300 | Combined | 84 | 90 | 86 | 83 | 17 |

For example, the 88 reviews from ranked triplets on 260749 all matched a merger. Reviewing the next 12 proposals found four more. On 260753 the same cutoff already produced four unmatched reviews and missed 18 of the 100 mergers. At 100 reviews, the trajectory detector with training ranks reached 81, 82 and 75 matches in order of increasing population. The earlier triplet model reached 90, 92 and 89.

**Training ranks can save substantial review time.** On 260753, the standalone trajectory model with ranks from the current recording proposed 1,552 contacts and matched 77 at the fixed cutoff of 0.605273. Using the same cutoff and [ranks from training](trajectory-only.md#use-training-ranks-when-collisions-are-rare) gave 107 reviews with 76 matches. The change removed 1,444 unmatched reviews at the cost of one net match.

There is **one draw per population**. The random particle arrangements and backgrounds also changed. At the lowest population the simulator needed a second seed to schedule all 100 mergers. See the [retry rule and recording definitions](validation-protocol.md#which-data-answer-which-question). These results cannot isolate a causal effect of particle density. Include a [zero-merger control](performance.md#what-happened-with-no-prescribed-mergers) when testing false alarms on your instrument.

## Are the time, location and particle identities correct?

For 260746 we compared the **1,699 mergers** that all five methods below located under the projected rule in their first 2,000 reviews. They form a common subset with a time and XY gate. A missed contact contributes to the counts above and has no error value here. We report absolute time and depth errors and the lateral distance in XY.

| Method | Mean time error (frames) | Mean XY (µm) | Median depth error (µm) | 95th percentile (µm) | Mean depth error (µm) | Depth error above 500 µm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released image model, depth aligned | 0.636 | 41.90 | 50.83 | 1,162.17 | 420.75 | 141 |
| Refit image model with timing and XY projection | 0.372 | 27.42 | 7.39 | 68.00 | 52.15 | 12 |
| Trajectory v6 with training ranks | 0.395 | 29.56 | 7.37 | 59.12 | 88.33 | 13 |
| Ranked triplets | 0.052 | 11.94 | 4.63 | 18.25 | 30.60 | 1 |
| Combined detectors | 0.053 | 11.85 | 4.63 | 18.17 | 6.85 | 0 |

For ranked triplets, one depth error exceeded 5,000 µm in that common subset. It helps explain why the mean exceeds the 95th percentile. Ambiguous projected assignments can contribute to this tail. On 260745, the equivalent five-method intersection contained 1,713 mergers. The two principal methods each had a median absolute depth error of 4.34 µm and a mean of 6.87 µm there.

An event can meet the 3D tolerances while referring to the wrong particle. We checked the two observed parents and the child **after** matching, without changing any scores. These are the results for ranked triplets at the larger review limit. A missing assignment means at least one required observation lacked a truth mapping.

| Recording | Strict matches | All three IDs verified | Missing assignment | Conflicting ID | Exact frame among strict matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 260745 | 1,922 | 1,771 | 93 | 58 | 1,859 |
| 260746 | 1,930 | 1,808 | 74 | 48 | 1,857 |
| 260756 | 91 | 89 | 2 | 0 | 91 |
| 260749 | 92 | 89 | 0 | 3 | 86 |
| 260753 | 90 | 81 | 4 | 5 | 86 |

For measurements of parent diameters or momentum, inspect [the proposed identities](identity-review.md) as well as the contact position.

## How long did prediction take?

For the current [single-command workflow](combined.md), see the [separate comparison including smoothing and file outputs](combined.md#time-the-complete-command). The figures here describe the version frozen before evaluation.

Each row is one run of the frozen version on an Intel Core i7-14700K with four pinned CPU threads and the [native extension](performance.md#speed-up-inference-on-a-cpu). The detector columns include model loading, inference and all required upstream detector computations, starting from tables in memory. File reads and output writes are separate. The combination needs both tables. Ranked triplets need only raw linked observations.

| Recording | Raw observations | Read raw (s) | Read and check smoothed (s) | Ranked triplets (s) | Trajectory with training ranks (s) | Combined (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 260745 | 1,225,281 | 0.050 | 0.061 | 0.355 | 2.629 | 3.019 |
| 260746 | 1,223,239 | 0.049 | 0.059 | 0.373 | 2.579 | 2.985 |
| 260756 | 614,534 | 0.032 | 0.033 | 0.104 | 0.672 | 0.789 |
| 260749 | 1,215,404 | 0.054 | 0.066 | 0.183 | 1.551 | 1.752 |
| 260753 | 1,799,644 | 0.067 | 0.079 | 0.305 | 3.016 | 3.348 |

On 260746, saving the prediction Parquet took another 0.007 s for ranked triplets and 0.078 s for the combination. Hologram processing, linking and smoothing are outside the table. For perspective, on 260745 those [three stages took 485, 247 and 13 seconds](validation-inputs.md#how-long-did-the-measurement-take) with the calibrated interval.

The released image cascade took 263.68 s on 260745 and 239.06 s on 260746. The refitted cascade took 254.69 and 242.35 s. Both used an RTX 4080 SUPER for fresh collision crops, 12 phase iterations, 2,048 px padding and CPU reference trees. Those timers include workflow inputs and file outputs. The two scopes differ, so these times do not establish an end-to-end speed ratio. See [alternating timing trials](review-speed.md) for repeated comparisons and subsequent optimizations on development recordings.

## Read the results without downloading images

The five CSV files and one JSON file below contain aggregates only. They cover **all 17 settings** on each high-rate recording, **all 18 settings** on each lower-rate recording and the three measurement choices on 260745. The [protocol](validation-protocol.md#compare-the-saved-event-tables) maps the column names to inference commands, including shared predictions and unshifted depth diagnostics.

| File | Contents |
| --- | --- |
| [Operating points](validation-points.csv) | 546 rows. For each detector and matching rule, one fixed score cutoff and two review limits. The reference for gains and losses appears on each row. |
| [Ranking curves](validation-curves.csv) | 182 summaries, including AP, maximum recall, first prefix reaching 90% recall when possible, maximum F1 and prediction hashes. Curve-derived thresholds are descriptive. |
| [Paired changes](validation-paired.csv) | Counts of true mergers located by both methods, only one or neither. Each row identifies the reference. |
| [Localization](validation-localization.csv) | Errors on each method's projected matches and on the shared subset from the prespecified panel. Signed errors use prediction minus truth. |
| [Identities](validation-identities.csv) | Counts for the selected standalone detectors, including individual conflicts and missing assignments. |
| [Recording details](validation-records.json) | Measurement and tracking errors, denominators, depth groups, run timings, model and table hashes. |

From the source directory, this example lists every detector's strict results at 2,000 reviews on the new draw. Change the scene and selection to `260753` and `"fixed"` to inspect the cutoff results on the denser rare-event recording.

```python
import pandas as pd

points = pd.read_csv("docs/validation-points.csv", float_precision="round_trip")
rows = points.query(
    "scene == 260746 and comparison == 'detectors' and protocol == 'strict' and selection == 'budget_2000'"
)
print(rows[["method", "predicted_events", "matched_events", "unmatched_reviews", "missed_events"]])
```
