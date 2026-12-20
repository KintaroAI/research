# vm-00209 · Competition with local cooperation

**Complete · 2026-12-20.** Source `exp/vm-00209` · [Task 00224](../tasks/00224-cooperation.md) · [Router](../dev/coop_model.py) · [Training](../dev/composite_train.py) · [Scoring](../dev/coop_eval.py) · [Makefile](Makefile)

**Local cooperation kept parts of a moving square together, but it also grouped different squares.** When one square straddled a tile boundary, all its tiles chose the same two experts **80.56%** of the time with Coop, up from **23.01%** with Persist. The center had the same pair before and after a boundary crossing in 74.40% of cases, up from 27.82%. At the centers of two nearby squares, pair matches also rose from 3.62% to 32.39%.

**Forecast accuracy was essentially unchanged.** At +16 on unfamiliar combinations of appearance and motion, Coop scored **13.86%**, Persist **14.20%** and Fixed **14.10%**. Coop also took longer. Neither seed gained the planned two points against the previous routers. Keep Fixed as the simple sparse reference. Before refining how groups form, test how much it matters which experts process each patch.

## What changed when the patches voted together?

Fixed chooses a pair from local contrast. Persist uses recent motion and holds the winners for up to eight extra frames. Coop adds one rule to Persist. Neighboring tiles with compatible movement sum their votes and share a pair and timer. The choice stays at two of twenty experts per position in the third feedforward layer. All three routers are deterministic on the same observations. Their identical routing statistics across seeds therefore represent one comparison.

**Same pair** and **Other square** are the percentages of matches with the earlier pair at the same square and at another square, respectively, on 1,180 paired four-frame crossings. **Adjusted** subtracts the second from the first. The next three columns use the same subtraction for centers staying within a tile, crossings over the final observed transition and crossings over eight frames. All differences are in percentage points.

| Router | Same pair | Other square | Adjusted | Stayed | Last crossing | 8 frames | Motion law | Shade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 1.16 | 2.28 | -1.12 | 2.59 | -2.56 | -0.87 | 36.60 | 33.08 |
| Persist | 27.82 | 2.64 | 25.18 | 78.16 | 56.01 | 14.40 | 33.81 | 33.74 |
| Coop | 74.40 | 6.78 | 67.62 | 74.36 | 82.71 | 40.35 | 36.16 | 33.53 |

Adjusted retention rose by **42.44 points** versus Persist, clearing the planned ten-point gain. That improvement depended on the timing of the crossing. Across the five observed transitions, Coop scored **83.93, 82.90, 2.07, 85.45 and 82.71 points**. Persist scored 2.81, 60.56, 0.46, 6.62 and 56.01. For an uninterrupted link from the first grid the timer expires on the third transition, when the group competes again.

The last two columns show how often a lookup from the pair alone identifies the motion law or shade on separate recordings. The lookup uses fully visible centers in distinct tiles, fits on recording 1001 and scores on 3001–3003 across all six assignments. Chance is 33.33%. Coop's pair gave little information about the motion law. These checks do not tell us what its activations encode.

![Forecast accuracy over training, pair reuse during crossings, and agreement on one split object versus separate objects](images/curves.png)

## What happens when two squares approach?

The first four columns are percentages of matching unordered expert pairs. The first two compare neighboring tiles on one square and then all its tiles at once. The next two compare center tiles of distinct squares. The final columns give individual accuracy at +16, by seed and distance at the last input.

| Router | Split edges | Whole split square | Nearby centers | Distant centers | Near +16 seed 1 | Near +16 seed 2 | Far +16 seed 1 | Far +16 seed 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | — | — | — | — | 10.87 | 6.64 | 17.21 | 13.56 |
| Fixed | 1.42 | 1.25 | 2.26 | 2.57 | 10.49 | 9.01 | 17.41 | 16.89 |
| Persist | 25.31 | 23.01 | 3.62 | 1.97 | 10.60 | 8.75 | 17.54 | 17.87 |
| Coop | 82.19 | 80.56 | 32.39 | 3.69 | 11.50 | 8.92 | 17.48 | 16.22 |

There were 4,759 observations of a split square and 7,357 shared edges, 945 nearby pairs and 6,326 more distant pairs. Proximity scores at +16 cover 283 near and 912 far targets. Counts precede the repeats across recolorings, saves and models.

Coop exceeded the five-point tolerance for additional nearby matches, with a **28.78-point increase** over Persist. This fails the second part of the routing test. The increase for distant pairs was only 1.72 points. The nearby forecast scores did not drop relative to Persist in these two seeds, so we cannot attribute the forecasting result to these matches.

The group itself and the expert IDs give different answers. Coop put all parts of a split square in one connected group **75.82%** of the time and put the center tiles of two nearby squares in one group **20.82%** of the time. Distant centers shared a group only **0.29%** of the time. Separate groups can inherit the same previous pair or vote for the same winners.

### When the two goals conflict

We added an [exploratory check](../dev/coop_conflicts.py) using the true square footprints for scoring. In 463 of the 945 nearby pairs, one square extended into the tile containing the other's center. In such a case, giving the first square one pair across its entire footprint necessarily gives both centers the same pair. The two squares can be fully visible and occupy different pixels.

| Nearby cases | Count | Persist same pair | Coop same pair | Coop same group |
|---|---:|---:|---:|---:|
| A square entered the other's center tile | 463 | 5.28% | 43.28% | 33.68% |
| Neither entered the other's center tile | 482 | 2.10% | 21.92% | 8.35% |

These rates average recordings equally. Pooling counts over all three recolorings, 471 of 593 group joins (79.43%) occurred in the first category. Tile size creates a real conflict, yet even the second category had many more matches under Coop.

In the example below, the bouncing square carries experts 7 and 8 across the highlighted boundary. At the bottom, the other two squares are 8.1 pixels apart. Coop put both center tiles in one group with experts 9 and 15.

![One successful handoff and two separate moving squares assigned to the same group in the same scene](images/crossing.png)

The [video generator](../dev/coop_media.py) uses the same nine observation-selected scenes as vm-00208, seed 1 at 60k on recording 1001, combination 3. During the history, teal marks other tiles grouped with the highlighted center. During forecasts, yellow corners mark the true position. Coop kept the pair across six of the nine selected crossings, Persist across one and Fixed across none. These examples illustrate the mechanism. The rates above use the full evaluation. The 72-second movie is in `~/data/research/visual-motor-agent/exp_00209/videos/cooperation.mp4`.

## Forecasts on unfamiliar combinations

Each entry is a percentage averaged over the last six saves. The first five scores use combinations 3–5. Original and Trained cover assignment 0 and assignments 0–2 respectively.

| Model | Seed | +8 | +16 | +32 | All three +8 | All three +16 | Original +16 | Trained +16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1 | 49.48 | 14.15 | 2.57 | 14.35 | 0.27 | 13.95 | 14.04 |
| Fixed | 1 | 51.17 | 14.37 | 2.29 | 15.17 | 0.30 | 14.57 | 14.38 |
| Persist | 1 | 49.52 | 14.27 | 2.65 | 14.55 | 0.28 | 14.41 | 14.56 |
| Coop | 1 | 52.03 | 14.43 | 2.36 | 16.77 | 0.29 | 14.44 | 14.46 |
| Dense | 2 | 49.85 | 10.92 | 1.58 | 16.16 | 0.25 | 11.22 | 10.89 |
| Fixed | 2 | 48.77 | 13.83 | 2.33 | 13.29 | 0.34 | 13.95 | 13.86 |
| Persist | 2 | 49.85 | 14.13 | 2.30 | 15.44 | 0.43 | 13.66 | 13.80 |
| Coop | 2 | 48.99 | 13.28 | 2.23 | 14.35 | 0.22 | 13.36 | 13.30 |

Coop gained 0.17 points against Persist in seed 1 and lost 0.85 in seed 2. Against Fixed the differences were +0.06 and −0.55. Omitting one late save at a time gave ranges of −0.09 to +0.38 and −1.10 to −0.59 against Persist. The corresponding ranges against Fixed were −0.12 to +0.32 and −0.99 to −0.23. Differences use the unrounded values.

Coop gained 0.28 and 2.36 points against Dense. In seed 2 Dense developed more slowly. The original combination improved by 6.16 and 5.86 points for Coop relative to its own 20k save. Replay continued to include it. Joint +8 accuracy led both sparse controls in seed 1 and trailed Persist in seed 2.

| Unseen +16 | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| Dense 1 | 12.14 | 13.54 | 12.91 | 13.54 | 16.39 | 16.39 |
| Fixed 1 | 12.95 | 13.15 | 13.28 | 14.72 | 15.16 | 16.94 |
| Persist 1 | 11.77 | 14.13 | 15.18 | 13.81 | 14.44 | 16.26 |
| Coop 1 | 12.32 | 13.35 | 14.29 | 15.25 | 15.65 | 15.74 |
| Dense 2 | 7.56 | 8.81 | 10.21 | 9.38 | 14.35 | 15.21 |
| Fixed 2 | 10.61 | 13.80 | 13.32 | 15.03 | 14.46 | 15.75 |
| Persist 2 | 11.86 | 13.76 | 13.37 | 14.49 | 15.36 | 15.95 |
| Coop 2 | 12.27 | 11.64 | 11.24 | 14.64 | 13.70 | 16.20 |

### Crossings and reliance on the branches

The first four columns show +16 accuracy for 257 targets that crossed a boundary on the final observed transition and 986 that stayed. The final four columns cover all eligible targets on unseen combinations at **60k only**, before and after removing both selected expert outputs.

| Model | Crossed 1 | Stayed 1 | Crossed 2 | Stayed 2 | 60k full 1 | Removed 1 | 60k full 2 | Removed 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 14.31 | 16.20 | 13.92 | 11.83 | 16.39 | — | 15.21 | — |
| Fixed | 16.22 | 15.86 | 16.99 | 14.96 | 16.94 | 15.89 | 15.75 | 15.51 |
| Persist | 15.46 | 16.36 | 16.88 | 15.67 | 16.26 | 15.87 | 15.95 | 15.36 |
| Coop | 15.77 | 16.19 | 14.62 | 14.88 | 15.74 | 15.67 | 16.20 | 16.35 |

Coop's forecasts after crossings fell short of Fixed in both seeds. At 60k the +16 score moved by less than 0.2 points in either direction when we removed Coop's branches. A [paired check added during review](../dev/coop_flips.py) shows how that average hides changes. Removing the branches turned 3.07% of eligible targets from hits into misses in seed 1, and 3.00% from misses into hits. In seed 2 the rates were 3.44% and 3.59%. In all, **6.07% and 7.04%** of individual outcomes changed. The branches affected placement or detection, with nearly equal gains and losses at this threshold. Removing them also reduces active width, so this test cannot tell us whether a different pair would have done equally well.

### Where forecasts fail

Percentages average both seeds at +16 except the final column. The identity-free check matches detections to targets one to one, ignoring shade.

| Model | +16 | Bounce | Orbit | Varying speed | Overlap | Clear | Ignore shade | Detected | Joint +32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 12.54 | 16.96 | 9.80 | 10.91 | 10.61 | 14.98 | 14.24 | 70.37 | 0.00 |
| Fixed | 14.10 | 20.56 | 10.71 | 11.10 | 12.06 | 16.67 | 15.31 | 76.31 | 0.00 |
| Persist | 14.20 | 20.57 | 10.70 | 11.41 | 11.95 | 17.05 | 15.37 | 75.20 | 0.00 |
| Coop | 13.86 | 19.10 | 10.60 | 11.94 | 11.60 | 16.69 | 15.15 | 73.73 | 0.00 |

Coop detected shapes far more often than it placed them correctly. Detections averaged roughly 37–39 pixels versus 49 in a solid square. Dropping the shade requirement helped little. At +16 all three were correct together in 0.26% of eligible Coop forecasts. At +32 joint accuracy was at the floor for every arm.

### Cost

Updates per second come from each full training run. The 32-frame forecasts were timed again on the RTX 4090 with resident inputs, including routing and decoding, excluding scoring. Times are the mean of the two per-seed medians over 40 repetitions after six warm-ups. The last column covers the whole batch.

| Model | Updates/s 3090 | Updates/s 4090 | One clip, ms | 32 clips, ms |
|---|---:|---:|---:|---:|
| Dense | 115.61 | 185.04 | 13.36 | 13.26 |
| Fixed | 103.41 | 163.13 | 18.36 | 19.11 |
| Persist | 101.61 | 159.72 | 22.77 | 23.26 |
| Coop | 99.97 | 156.63 | 28.38 | 28.83 |

## How neighboring patches cooperate

The [previous test](../00208-motion/README.md) gave the winning experts eight extra frames before they had to compete again. As a square crossed a boundary, its leading edge could already have a different pair. The question here is whether nearby patches can recognize a shared motion signal and agree on who should process it.

The camera sees 24 grayscale frames. A four-frame group forms one grid of 16 tiles, each covering 16 × 16 pixels. The [new router](../dev/coop_model.py) works within each of these six grids.

1. **Measure change.** Retain Persist's normalized per-tile features, active mask, temporal links and local expert scores. Each feature contains signed deviations from the four-frame mean in each 4 × 4 pixel bin, their magnitudes and absolute changes. A tile is active if a bin changes by more than two gray levels. Estimate the location of change by weighting bin locations by absolute change.
2. **Estimate direction.** For each successive pair of frames, multiply the negative pixel change by the spatial gradient of the summed images. Sum these vectors over all pixels of the tile and all three intervals, then normalize. This gives a rough direction. Multiple movements can contribute to it.
3. **Form groups.** Link edge neighbors if both are active, their change locations are no more than ten pixels apart and their nonzero direction vectors are within 60 degrees. Pool across connected tiles. A chain can connect two tiles that would fail the test directly. Blank tiles stay separate.
4. **Compete.** The [earlier router](../dev/motion_model.py) links a tile to the nearest active change within ten pixels in the previous grid, adding 0.8 times its accumulated evidence. Each tile projects its evidence onto 32 groups of ten scores. The winner in each group votes over 20 experts. Coop sums these votes across all member tiles and selects the top two for the group.
5. **Hold the choice.** Among members with a temporal link, let the one with the greatest total absolute pixel change supply the previous pair and timer. Ties favor the first tile in row-major order. Inherit for up to two more grids after a fresh choice. Once the timer expires or all links disappear, use the current vote. An isolated tile with an isolated history behaves like Persist.

This is a fixed rule. The experts learn from the forecast objective. The rule sees the grayscale pixels. It receives no supplied velocities, class labels, object locations, shade assignments or grouping targets. The two selected experts account for 10% of the expert bank at one position in one block. The shared branch, attention, other five blocks, encoder and decoder remain active. Many different experts can run within a scene.

### What stayed fixed

Use the [same three-square world](../00207-composite/README.md#what-changes-in-the-movies), training and frozen exams. The squares bounce, orbit or vary their velocity, sometimes occluding one another. Assignment 0 maps them to three shades for the first 20k ticks. Assignments 1 and 2 alternate for another 40k. Training includes every individual pairing of shade and law. Three combinations of those pairings remain unseen. We use only recordings 1001 and 3001–3003. The final exam stays sealed.

The third feedforward layer uses a shared width of 384 plus two branches of 192, matching Dense's active width of 768. Fixed, Persist and Coop have 5,443,908 trainable parameters and start with the same weights per seed. Coop trained from scratch. Dense and Fixed reuse the vm-00207 runs. Persist reuses vm-00208. The [trainer](../dev/composite_train.py) gives each run 56,280 updates on 120 episodes of 500 ticks. An update uses the newest 32-frame window plus seven uniformly replayed windows. No window crosses an episode boundary. The optimizers are AdamW at 0.0003 with zero weight decay.

The Transformer predicts eight future frames jointly from 24 observations. Future slots of routed models copy the last choices at the same locations. The next step uses predicted codes and the router sees the decoded predictions. Persist and Coop reuse the decisions and timers for four overlapping grids and compute two new grids at each step. Independent windows start fresh. Tracking metrics use observed grids only. They cannot establish that a pair follows the object through the unobserved future.

### How to read the scores

Each of four open recordings has 128 starts. Recoloring the same trajectory in six ways gives 3,072 forecasts per save. The [detector](../dev/composite_score.py) looks for compact shapes in the decoded images. A hit requires the correct shade within two pixels of a target that is at least half visible. A missing eligible target is a miss. Joint accuracy requires three eligible targets and three hits. Overlap includes any occlusion from the beginning of the input through the scoring tick.

The [plan](../tasks/00224-cooperation.md) requires at least two percentage points more accuracy at +16 than **both** Persist and Fixed in each seed, with no more than two points lost on assignment 0. The primary forecast and routing comparisons weight the four recordings, three held-out assignments and six late saves equally. We use every 5k save from 35k to 60k. Repeated measurements on the same trajectories and two training seeds make this a pilot.

The [routing measures](../dev/coop_tracking.py) compare unordered pairs. For crossings, require a fully visible square with no other center in its tile at both endpoints. Each of the other two squares must also be fully visible and alone in its center tile at the earlier endpoint. Subtract the mean match rate with those two earlier pairs from the match rate with the target's own earlier pair. Pool the five transitions within each recording and assignment. The +16 crossing forecast uses the final transition and requires visibility at +16, without the controls. Eight-frame comparisons check endpoints only.

The proximity test uses pairs of fully visible squares, each alone in its center tile, at all six observed endpoints. Near means Euclidean center distance of at most 16 pixels. For +16 forecast accuracy we classify each eligible target once by its nearest qualifying neighbor at the last input. Targets without a qualifying neighbor have no proximity score. For split-square agreement, require full visibility. Include every tile containing even one pixel of the square. A split at a corner contributes four shared edges and one whole-square comparison.

## Reproduce

Use the [Makefile](Makefile) with unmodified vm-00207 and vm-00208 result folders, including their checksum manifests. Local copies are faster. The two Python environments are described in the [project instructions](../CLAUDE.md#build-test-run-from-dev). The data archive is `~/data/research/visual-motor-agent/exp_00209/`.

```sh
cd visual-motor-agent/00209-cooperation
export OUT=$(mktemp -d)
export PREVIOUS=$HOME/data/research/visual-motor-agent/exp_00207
export MOTION=$HOME/data/research/visual-motor-agent/exp_00208
make regression
make -j2 parity
make -j2 run
make score
make latency
make tables
make check
make media
make verify
```

Use PCI order, the RTX 3090 for seed 1 and the RTX 4090 for seed 2, scoring and timing. For one card set `CARD1=0 CARD2=0 EVALCARD=0` and use `-j1`. Exact pixel verification depends on the evaluation GPU and library versions.

All 184 regression tests passed. The grouped operations and gradients agreed with the reference within tolerance. On both GPUs the captured graph matched eleven eager updates exactly. True images scored 100% on eligible targets and blank images 0%. Copying the last input scored 0.53% at +16 on unseen combinations.

The [independent audit](../dev/coop_check.py) checked 154 reference files against the two earlier archives and verified the training inputs, replay, initial weights and optimizer records. It recounted 718,848 images in 78 archives and checked 3,072 corresponding movie frames. It independently reconstructed all 294,912 observed tile choices across the open inputs, including grouping and hold timers, and matched the tracking, proximity and split-square results. A separate check using visible pixels agreed with the footprint classification. The independent routing reconstruction covers observed inputs only.

From a clean export of `exp/vm-00209`, we verified the source and configuration digests, reran the regression tests and GPU parity checks and repeated the independent recount. [Replaying both new runs](../dev/motion_verify.py) from their checkpoints reproduced all 184,320 scored images, 55,296 first-pass route maps and 8,192 movie-source frames exactly. All six summaries, the two figures and the video matched byte for byte. We did not retrain the models or repeat the timing measurements.

## Next

Use the frozen checkpoints to test whether **the choice of experts matters**. Swap which active locations receive which pairs while preserving branch use and active width. Keep empty tiles unchanged. Score the same starts against normal routing and branch removal. If the assignment makes little difference, prioritize training the branches to contribute distinct predictions. If it matters, test a finer routing grid where two nearby objects can be represented separately.
