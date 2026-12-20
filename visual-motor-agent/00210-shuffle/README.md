# vm-00210 · Does it matter which experts win?

**Complete · 2026-12-20.** Source `exp/vm-00210` · [Task 00225](../tasks/00225-shuffle.md) · [Experiment](../dev/shuffle_eval.py) · [Tables](../dev/shuffle_tables.py) · [Audit](../dev/shuffle_check.py) · [Makefile](Makefile)

**Coop gained 0.26 percentage points from its original expert assignments.** With two of twenty experts still active at each position, shuffling their assignments reduced accuracy 16 frames ahead from **13.86% to 13.60%**. Removing both branches reduced it to **13.34%**. The four shuffles changed the expert pair on 71.65% of active uses. The original assignments had a small advantage over redistributing the same pairs.

**Fixed showed the most consistent sensitivity to shuffling.** It lost 0.56 points in each seed. Averaging the four shuffles, the original assignments won at all six late saves in both seeds. Persist was nearly unchanged. None reached the planned two-point advantage in both seeds. These results give little reason to make the routing rule more elaborate before testing how the experts learn.

## What each model gained from its assignments

Scores are percentages of eligible targets on unfamiliar combinations of shade and motion at +16. The final two columns are differences in percentage points, computed before rounding. Each row averages six checkpoints. Shuffled also averages four permutations of the active tiles.

| Model and seed | Normal | Shuffled | Removed | Normal − shuffled | Normal − removed |
|---|---:|---:|---:|---:|---:|
| Coop 1 | 14.43 | 14.20 | 14.05 | 0.23 | 0.39 |
| Coop 2 | 13.28 | 13.00 | 12.64 | 0.29 | 0.64 |
| Persist 1 | 14.27 | 14.25 | 13.83 | 0.02 | 0.44 |
| Persist 2 | 14.13 | 14.14 | 13.91 | -0.01 | 0.23 |
| Fixed 1 | 14.37 | 13.81 | 13.56 | 0.56 | 0.80 |
| Fixed 2 | 13.83 | 13.28 | 13.32 | 0.56 | 0.52 |

Coop gained 0.23 and 0.29 points against shuffling in its two seeds. At the final checkpoint alone the differences reversed to −0.05 and −0.11. Omitting one checkpoint at a time left gains of 0.18–0.28 and 0.13–0.37 points. Fixed stayed ahead by 0.52–0.63 and 0.49–0.61 points under the same check. Persist's ranges included zero in both seeds. These are sensitivity checks on two trained models per rule, with no estimate of population uncertainty.

![Differences by checkpoint for both training seeds and individual gains and losses after each intervention](images/curves.png)

### Normal minus shuffled at +16

Each entry below is a difference in percentage points. The first table averages over shuffles. The second averages over saves. Draw IDs correspond to the archived files.

| Model and seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| Coop 1 | 0.15 | 0.18 | 0.27 | 0.37 | 0.46 | -0.05 |
| Coop 2 | 0.30 | 0.08 | 0.24 | 1.10 | 0.11 | -0.11 |
| Persist 1 | 0.18 | 0.40 | 0.15 | -0.15 | 0.02 | -0.48 |
| Persist 2 | -0.20 | -0.21 | -0.12 | 0.10 | -0.06 | 0.45 |
| Fixed 1 | 0.71 | 0.20 | 0.61 | 0.41 | 0.67 | 0.73 |
| Fixed 2 | 0.51 | 0.29 | 0.88 | 0.52 | 0.54 | 0.61 |

| Model and seed | Draw 0 | Draw 1 | Draw 2 | Draw 3 |
|---|---:|---:|---:|---:|
| Coop 1 | 0.22 | 0.30 | 0.23 | 0.16 |
| Coop 2 | 0.29 | 0.38 | 0.22 | 0.26 |
| Persist 1 | 0.08 | 0.08 | 0.03 | -0.11 |
| Persist 2 | 0.07 | 0.00 | -0.04 | -0.06 |
| Fixed 1 | 0.50 | 0.58 | 0.50 | 0.65 |
| Fixed 2 | 0.50 | 0.57 | 0.43 | 0.72 |

## How much actually moved?

Each reassignment moved whole pairs between tiles. Two tiles can have the same two expert IDs already, especially under Coop. A different source therefore need not change which expert weights run. The table shows the percentage of positions that actually received a different unordered pair, averaged over seeds, draws and saves.

| Model | Observed | Predicted | All active uses | All uses |
|---|---:|---:|---:|---:|
| Coop | 71.00 | 72.37 | 71.65 | 24.33 |
| Persist | 92.38 | 95.66 | 93.69 | 31.74 |
| Fixed | 98.05 | 98.01 | 98.03 | 69.00 |

Observed and Predicted count the six distinct input grids of each kind once each. All active uses counts every active position as often as it is evaluated across four passes, including the copies at the blank queries. All uses divides the same changed count by every position, including inactive ones.

The intervention was stronger for Fixed. It treats even small contrasts in decoded images as active. The other two use a change threshold and Coop makes neighboring pairs more alike. The same shuffle procedure therefore changed 69.00% of all uses for Fixed and 24.33% for Coop. The larger effect for Fixed cannot by itself establish stronger specialization. The measured effects are specific to each router's active set.

## What the average hides

These are percentages of all eligible targets at +16. Lost means a normal hit turned into a miss under the intervention. Gained means a normal miss turned into a hit. Flipped counts either event. The first three columns use shuffled assignments. The final three use branch removal.

| Model and seed | Lost | Gained | Flipped | Lost, removed | Gained, removed | Flipped, removed |
|---|---:|---:|---:|---:|---:|---:|
| Coop 1 | 2.76 | 2.54 | 5.30 | 3.25 | 2.87 | 6.12 |
| Coop 2 | 2.85 | 2.56 | 5.41 | 3.38 | 2.74 | 6.13 |
| Persist 1 | 2.79 | 2.77 | 5.56 | 3.61 | 3.17 | 6.78 |
| Persist 2 | 2.66 | 2.66 | 5.32 | 3.08 | 2.85 | 5.93 |
| Fixed 1 | 4.43 | 3.88 | 8.31 | 4.54 | 3.73 | 8.27 |
| Fixed 2 | 4.37 | 3.81 | 8.18 | 4.13 | 3.62 | 7.75 |

Shuffling Coop changed the outcome on 5.30% and 5.41% of targets. The losses were nearly offset by gains on other targets. Even Persist, with almost no net change, switched more than 5% in each seed. Thus the identity of the expert pair affects individual forecasts. The normal choices deliver only a small net benefit at this threshold.

The [examples below](../dev/shuffle_examples.py) show how small shifts in the detected center can change the result. They are the first eligible reversal in each direction among fully visible squares detected under both conditions in this recording and assignment. They illustrate the two-pixel threshold. The rates above include missed detections as well.

![One hit becomes a miss and one miss becomes a hit after shuffling, with the detected center and two-pixel acceptance circle](images/reversals.png)

## Watching the swap

In this example the highlighted center at grid end −12 normally uses experts 7 and 8. The shuffle replaces them with 9 and 19 from the tile below. Every expert still receives exactly as many positions. The three continuations use their own predicted codes after the last observation.

![Example of an assignment swap, the expert pairs across observed time and three continuations alongside the truth](images/shuffle.png)

The [72-second video](../dev/shuffle_media.py) is stored at `~/data/research/visual-motor-agent/exp_00210/videos/shuffle.mp4`. It uses the nine previously selected crossings, Coop seed 1 at 60k, draw 0, recording 1001, held-out assignment 3. The examples were selected on observed visibility and movement, independently of forecast quality. Yellow marks the destination tile and teal marks its source on the normal map. All nine highlighted squares missed at +16 in all three conditions. These clips illustrate the swap, while the tables cover the full evaluation.

## Shorter forecasts and difficult cases

All columns are percentages averaged across both seeds. Crossed and Near use 257 and 283 eligible targets respectively before repeating trajectories for appearances and saves. Joint accuracy requires all three targets to be correct together.

| Model and condition | +8 | +16 | +32 | Joint +8 | Joint +16 | Joint +32 | Crossed +16 | Near +16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coop normal | 50.51 | 13.86 | 2.30 | 15.56 | 0.26 | 0.00 | 15.20 | 10.21 |
| Coop shuffled | 50.22 | 13.60 | 2.33 | 15.34 | 0.28 | 0.00 | 15.14 | 10.26 |
| Coop removed | 49.80 | 13.34 | 2.26 | 15.06 | 0.26 | 0.00 | 14.92 | 9.99 |
| Persist normal | 49.68 | 14.20 | 2.48 | 14.99 | 0.36 | 0.00 | 16.17 | 9.67 |
| Persist shuffled | 49.73 | 14.19 | 2.54 | 14.95 | 0.32 | 0.00 | 16.29 | 9.85 |
| Persist removed | 49.19 | 13.87 | 2.38 | 14.41 | 0.30 | 0.01 | 16.36 | 9.49 |
| Fixed normal | 49.97 | 14.10 | 2.31 | 14.23 | 0.32 | 0.00 | 16.61 | 9.75 |
| Fixed shuffled | 48.77 | 13.54 | 2.23 | 13.62 | 0.34 | 0.00 | 15.66 | 9.47 |
| Fixed removed | 48.76 | 13.44 | 2.40 | 13.48 | 0.27 | 0.01 | 15.57 | 9.42 |

At +8, before any feedback from predicted frames, Coop lost 0.30 points with shuffling and Fixed lost 1.20. At +16, Coop's original assignments gave little advantage immediately after a tile crossing or for nearby objects. The full-scene measure at +32 was near its floor.

## Intervention

[vm-00209](../00209-cooperation/README.md) made the expert pair more likely to stay with a moving square. At 60k, removing the expert outputs barely changed aggregate accuracy, although 6–7% of the individual hits and misses switched. Removal also cut active width in half in one layer. This experiment asks whether it matters **where** a fixed amount of expert work goes.

We used both existing training seeds of three models. [Fixed](../00207-composite/README.md) votes using local contrast, [Persist](../00208-motion/README.md) uses recent motion and a three-grid hold, and [Coop](../00209-cooperation/README.md) also lets neighboring tiles vote together. All use the same 384 shared hidden units plus two equally weighted 192-unit branches out of twenty in the third Transformer block. No weights changed.

1. **Record the normal forecast.** Starting with 24 observed frames, predict four blocks of eight. Each block reads six four-frame grids. Each grid has 16 spatial tiles. Store the twelve distinct input grids' choices, covering six observed grids and six from the normal model's decoded predictions. Blank future queries copy the last input grid twice.
2. **Check an identity replay.** Restart from the same 24 frames. Supply those recorded choices to the same frozen model. Require all 32 frames to match exactly.
3. **Shuffle at fixed workload.** Give each active tile a random priority. In increasing priority order each tile receives the next tile's whole pair, with the last receiving the first. Single active tiles and all inactive tiles stay put. A tile is active for Fixed if its pooled values vary anywhere in its four-frame clip. For Persist and Coop, at least one 4 × 4 pixel bin must change by more than two gray levels between successive frames in the clip. Use four draws, sharing priorities across training seeds, checkpoints and routers. The generator is NumPy's default generator seeded with the task number 225, recording, assignment and draw. Tiles in different clips or at different times never exchange pairs.
4. **Replay the changed choices.** Use the same reassignment each time a grid reappears in overlapping windows or is copied to future queries. Each shuffled run advances on its own predicted codes. Only the routing schedule comes from the normal forecast. No real future images enter the predictor. As a separate comparison, remove the two selected branch outputs and leave the shared path in place.

The permutation preserves the complete multiset of expert pairs for each grid of every clip, including blank queries. The same number of positions reach each expert with the same active width. Recording, shuffling and replaying the schedules adds work to the experiment. This is a comparison of assignments at equal expert workload, without a claim of equal wall time.

### Limits

The test measures the value of the original spatial assignment, including continuity across space and time. Shuffling can split a cooperative group or break a temporal hold. A penalty would not by itself establish specialization by motion law. Similar scores could also arise from compensation by the shared path. The normal model determines later routing and activity from its own predictions. This keeps expert usage matched but gives the shuffled forecast a routing signal from another trajectory. Only the first eight predicted frames depend exclusively on assignments derived from the observed history.

## Scoring

Use the same trajectory starts in all conditions, with four open recordings (1001 and 3001–3003), three unseen shade assignments (3–5) and 128 starts each. These are 1,536 clips per save, reusing the same paths under different appearances. The final exam stays unopened. The [detector](../dev/composite_score.py) sees the predicted pixels only. A hit requires a detection of the right shade within two pixels of the true center. Targets must be at least half visible. A missing detection counts as a miss. Joint accuracy requires all three eligible and correct.

The primary score is normal minus shuffled accuracy at +16. Pool eligible targets within each recording and assignment, then weight recordings, assignments, draws and six saves equally. Compare seeds separately. The [plan](../tasks/00225-shuffle.md) set a two-point threshold in each training seed. Reusing the same data under different shuffles does not give more independent training seeds.

For the crossing subset, the center moves between tiles during the last four-frame transition, with the square fully visible and alone in its center tile at both endpoints. The nearby subset requires the target and a neighbor within 16 pixels to be fully visible at the last input. Both centers must be alone in their respective tiles. Both subsets require the usual eligibility at +16.

## Reproduce

Run the [Makefile](Makefile) with the unmodified earlier archives, including their checksum manifests. For speed use local copies. We used the same RTX 4090 in PCI order as the original scoring runs, with the two [project Python environments](../CLAUDE.md#build-test-run-from-dev). The frozen weights and original forecasts stay in their source archives. New outputs are in `~/data/research/visual-motor-agent/exp_00210/`.

```sh
cd visual-motor-agent/00210-shuffle
export OUT=$(mktemp -d)
export PREVIOUS=$HOME/data/research/visual-motor-agent/exp_00207
export MOTION=$HOME/data/research/visual-motor-agent/exp_00208
export COOP=$HOME/data/research/visual-motor-agent/exp_00209
make regression
make run
make tables
make check
make media
make verify
```

Set `EVALCARD` to choose a different GPU index. The replay requires exact pixels, and different hardware or library versions can change rounding. `make verify` compares the recorded device and software versions as well.

All 196 regression tests passed. The identity replay reproduced all 32 frames for each of the 55,296 reference forecasts. The original predictions matched the earlier archives at every scored horizon. At 60k the full removal readings also matched. The [CPU audit](../dev/shuffle_check.py) reread 995,328 scored frames, verified 221,184 shuffled schedules, checked 24,576 normal movie frames and matched the three scored horizons in all movie conditions. It independently reconstructed the active masks from observations and from normal predictions where full movies were available. It checked permutation order, untouched tiles, workload, matched outcomes and the summary by save and draw.

A clean export of `exp/vm-00210` matched the recorded source and configuration hashes and passed all 196 tests. It reproduced the 829,440 scored images from shuffling and branch removal, the recorded schedules, all 73,728 movie-source frames and the normal reference scores. The independent recount passed again. The summary, three figures and video matched byte for byte. No weights were updated.

## Next

Give the expert bank a specific prediction task. Freeze a trained shared predictor, then train the experts to correct its remaining errors using the same videos and replay schedule. Compare the corrections against the frozen predictor with experts off, and repeat the same shuffling test. If the branches help but shuffled assignments work equally well, compare with a single shared correction of equal active width. Redundant experts or counterbalancing gains and losses can yield similar averages. A consistent advantage for the original assignment would give a reason to pursue more specialized routing.
