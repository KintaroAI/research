# vm-00213 · Does a slow copy preserve useful corrections?

**Complete · 2026-12-20.** Source `exp/vm-00213` · [Task 00228](../tasks/00228-slow.md) · [Training](../dev/slow_model.py) · [Evaluation](../dev/slow_eval.py) · [Tables](../dev/slow_tables.py) · [Audit](../dev/slow_check.py) · [Makefile](Makefile)

**The experts switch frequently within a world.** Even away from a world change in the Breakout and Discs clip, at least one of the 16 tiles changed its pair on 365 of 404 steps. Watch the yellow tile to see how long a single pair lasts. The earlier two-path selector changed only after each world change in this recording.

**Averaging stabilized scores but missed the accuracy target.** We tested whether a slow copy of the 20 experts and their gate could preserve useful corrections during long lives without replay. On unseen combinations 16 frames ahead, accuracy over the last six checkpoints averaged 14.57% for the slow copy, 14.11% for the live weights and 15.80% with the corrections turned off. These are means over two seeds.

## When do the experts switch?

The full Transformer always runs. Each tile has a budget of two experts, or 10% of the correction bank. Different tiles can recruit different experts at the same tick. The lit squares show the union of their choices. This is why the display can show many more than two active IDs.

- [20 experts on Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00213/videos/switch.mp4) shows **Live** and **Slow** on the same uninterrupted stream. Neither was trained on these worlds. Watch the 4 × 4 pair maps and the history of the yellow tile B2.
- [20 experts on moving squares](/home/user/data/research/visual-motor-agent/exp_00213/videos/shades.mp4) keeps the motion and depth order continuous and switches between familiar assignments 0 and 1. This isolates a change in appearance from an abrupt change of scene.
- [Two paths trained on Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00213/videos/worlds.mp4) shows an earlier, different selector from [vm-00200](../00200-automatic-mask/README.md). Both paths predict the last eight observations from the preceding 24. The one with lower pixel error wins. The input changes at frames 126, 251 and 376. The selected path changes at 129, 255 and 379, with no other flips after the 31-frame warm-up. This comparison uses its recorded 240k checkpoint and choices.

Each movie plays 500 consecutive observations at 12 fps, using recording 1001, copy 0. The [20-expert movies](../dev/slow_switch.py) use the 480k seed 1 checkpoints. The first 23 frames fill their context. Every subsequent frame shows the choices for the next eight-frame forecast from the most recent 24 observations. The bar in a tile gives the mixing weight of the first ID. The [two-path movie](../dev/slow_worlds.py) shows the same Breakout and Discs inputs at the same speed. Frame numbers start at one. Neither method is given a switch signal.

![One frame showing active expert IDs, all local pairs, and the history of a fixed tile](images/switch.png)

The table counts changes between consecutive frames. A pair changes when at least one expert ID changes, ignoring rank. **Within** compares two consecutive histories that lie entirely within the same visit (404 comparisons). **Transition** covers the first 24 frames of each new visit (72 comparisons). Tile rates count all 16 locations. The last two columns count whole frames in the within-visit group. Changes in the set of lit squares can miss a swap between locations.

| Stream and weights | Mean IDs lit | Within, tiles (%) | Transition, tiles (%) | Any tile changed | Lit set changed |
|---|---:|---:|---:|---:|---:|
| Breakout / Discs · Live | 6.81 | 13.07 | 21.70 | 365 of 404 | 242 of 404 |
| Breakout / Discs · Slow | 8.08 | 14.16 | 21.44 | 375 of 404 | 260 of 404 |
| Moving squares · Live | 10.13 | 15.56 | 18.84 | 380 of 404 | 253 of 404 |
| Moving squares · Slow | 9.81 | 13.49 | 15.02 | 368 of 404 | 297 of 404 |

These are illustrative clips from one seed. The two-path system trained on Breakout and Discs and makes one decision for a whole scene. Its task differs from selecting local corrections on moving squares.

On the three frames when the world actually changed, the Live bank changed pairs on 13, 8 and 14 tiles respectively. Inside a visit, individual tiles kept their pairs on about 87% of steps, yet the set of lit IDs changed on 60% of steps. Small changes in different places add up. Even on familiar moving squares the Live pair at B2 changed 68 times in 404 steady steps. The bank responds to changes within the scene. These counts alone cannot tell us whether a particular expert represents a world, an object or a type of motion.

## Accuracy 16 frames ahead

The first assignment stops appearing at 20k. The two current assignments alternate every 500 ticks. Unseen combinations use three other mappings of shade to motion. **Live** is the trained correction bank. **Slow** uses its moving average. **Dense** is the same shared model with corrections off. **Replay** is the earlier 35k–60k reference with seven extra history samples per optimizer step.

The main comparison averages six saves from 455k through 480k. Each entry is a percentage of eligible squares correctly located. Differences use percentage points before rounding. We asked for an advantage of at least two points over Live and separately over Dense in both seeds for each group. A broad benefit requires all six comparisons to pass.

| Seed and group | Live | Slow | Dense | Replay | Slow − Live | Slow − Dense |
|---|---:|---:|---:|---:|---:|---:|
| 1 · First | 13.11 | 12.93 | 14.33 | 16.11 | -0.19 | -1.40 |
| 1 · Current | 14.13 | 14.31 | 16.54 | 17.35 | 0.19 | -2.22 |
| 1 · Unseen | 14.11 | 14.26 | 16.39 | 17.11 | 0.16 | -2.13 |
| 2 · First | 12.56 | 12.60 | 14.40 | 16.42 | 0.04 | -1.80 |
| 2 · Current | 14.07 | 15.13 | 15.39 | 18.43 | 1.06 | -0.26 |
| 2 · Unseen | 14.10 | 14.87 | 15.21 | 18.15 | 0.77 | -0.34 |

![Live and slow accuracy at each checkpoint, with frozen reference and variability over the final six saves](images/curves.png)

No group cleared either two-point test. The largest gain over Live was 1.06 points on the current assignments in seed 2. Slow finished below Dense on every group in both seeds, even when we omitted any one matched checkpoint from the late mean. The earlier replay run had the same total number of training windows as the long lives, spread across one eighth as many optimizer updates.

## Stability and early training

The first two numbers are means at 35k–60k. The remaining columns give the population standard deviation of the six checkpoint scores within each period, in percentage points. They describe variation over training time within a single seed.

| Seed and group | Live mean | Slow mean | Live SD to 60k | Slow SD to 60k | Live SD to 480k | Slow SD to 480k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · First | 15.14 | 15.38 | 0.50 | 0.25 | 0.82 | 0.24 |
| 1 · Current | 16.50 | 16.72 | 0.60 | 0.14 | 1.15 | 0.39 |
| 1 · Unseen | 16.65 | 16.70 | 0.31 | 0.10 | 0.91 | 0.33 |
| 2 · First | 14.79 | 15.33 | 0.90 | 0.34 | 1.44 | 0.42 |
| 2 · Current | 16.59 | 17.43 | 1.04 | 0.11 | 2.04 | 0.22 |
| 2 · Unseen | 16.16 | 16.74 | 0.89 | 0.18 | 1.58 | 0.18 |

Slow reduced the variation in all 12 comparisons across periods, seeds and groups. In seed 2 on unseen combinations, the late standard deviation dropped from 1.58 points to 0.18. The lower late variation held in all 36 checks omitting one matched checkpoint at a time. Even so, the slow mean on unseen combinations fell from 16.72% to 14.57% across the two periods. Scores fell on the assignments still being practiced too, so losing access to the first assignment cannot explain the entire decline.

## What survived the switch?

On the first assignment, ask for a gain of at least two points over Dense at 20k and losses of at most two points from that switch score at both later means. Each version is compared with its own earlier predictions. The last two columns count switch hits still correct at the exact endpoints, restricted to targets Dense missed.

| Seed and weights | 20k (%) | 20k − Dense | 35–60k − 20k | 455–480k − 20k | Kept at 60k | Kept at 480k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Live | 15.84 | 1.51 | -0.70 | -2.73 | 24 of 54 | 21 of 54 |
| 1 · Slow | 15.31 | 0.98 | 0.07 | -2.39 | 23 of 32 | 14 of 32 |
| 2 · Live | 15.12 | 0.72 | -0.32 | -2.56 | 37 of 74 | 34 of 74 |
| 2 · Slow | 15.85 | 1.45 | -0.52 | -3.25 | 34 of 49 | 23 of 49 |

All first-assignment hits at the switch, including those Dense got right, out of 1,521 eligible targets per seed. Counts pool targets across recordings.

| Seed and weights | Hits at 20k | Kept at 60k | New at 60k | Kept at 480k | New at 480k |
|---|---:|---:|---:|---:|---:|
| 1 · Live | 241 | 196 | 37 | 161 | 30 |
| 1 · Slow | 233 | 216 | 20 | 166 | 26 |
| 2 · Live | 230 | 168 | 79 | 158 | 60 |
| 2 · Slow | 241 | 200 | 27 | 162 | 31 |

Neither version reached the acquisition threshold. Slow had less than three half-lives of updates before the switch. It gained 0.98 and 1.45 points over Dense, then lost 2.39 and 3.25 points from its own switch scores by the late window. By 480k fewer than half the original Slow hits that Dense missed survived in either seed. Since the base already knew the first assignment and the initial gains were small, this test gives limited evidence about forgetting a newly learned skill.

## How far can it predict?

Unseen combinations, averaging the six saves at 455k–480k. Joint accuracy requires all three squares eligible and correct.

| Seed and weights | +8 | +16 | +32 | Joint +8 | Joint +16 | Joint +32 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Dense | 53.81 | 16.39 | 2.87 | 17.69 | 0.34 | 0.00 |
| 1 · Live | 50.41 | 14.11 | 2.13 | 16.26 | 0.17 | 0.00 |
| 1 · Slow | 50.29 | 14.26 | 1.88 | 16.06 | 0.11 | 0.00 |
| 2 · Dense | 55.85 | 15.21 | 1.95 | 21.03 | 0.54 | 0.00 |
| 2 · Live | 55.60 | 14.10 | 1.80 | 22.07 | 0.54 | 0.00 |
| 2 · Slow | 56.75 | 14.87 | 1.72 | 23.08 | 0.53 | 0.00 |

## Which pairs win?

These single checkpoints show accuracy at +16 on unseen combinations. Shuffled scores use four draws of the same spatial cycles as vm-00212. At each block we move the normal forecast’s recorded pairs, keeping their rank order and leaving mixing weights at the destination. The shuffled forecast uses its own predicted history but the recorded choices determine its routing. The last column compares the normal Live and Slow pairs, regardless of rank, in the first predicted block where both have identical inputs.

| Seed and tick | Live | Live shuffled | Slow | Slow shuffled | Slow difference | Same pair (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 · 60k | 16.78 | 14.33 | 16.59 | 14.65 | 1.93 | 48.16 |
| 1 · 480k | 14.09 | 6.81 | 14.18 | 6.19 | 7.99 | 55.35 |
| 2 · 60k | 17.76 | 10.62 | 16.55 | 12.33 | 4.22 | 51.86 |
| 2 · 480k | 15.56 | 1.12 | 14.69 | 1.04 | 13.65 | 73.50 |

Shuffling changed 93.68% and 93.15% of Slow's pairs at 60k, then 79.62% and 84.72% at 480k. Its advantage over shuffling missed the two-point threshold in seed 1 at 60k and cleared it in both seeds at 480k. A bad assignment can damage the forecast even when the correctly assigned experts add little over Dense.

[Forecast comparison video](/home/user/data/research/visual-motor-agent/exp_00213/videos/slow.mp4) · [Renderer](../dev/slow_media.py)

The same nine crossings selected from the observations in vm-00208 show the real future alongside each model at both checkpoints. These examples use recording 1001, assignment 3 and seed 1.

![A crossing with the true future alongside the live and averaged predictions at 60k and 480k](images/slow.png)

## Method

**One training trajectory per seed.** Repeat the [vm-00212 lives](../00212-latest/README.md) with the same initial weights, generator, single newest window per eligible tick and AdamW update. No random draws from memory. Adjacent windows overlap by 31 frames. The 960 episodes each contain 500 frames, with 469 valid 32-frame windows. Each seed therefore gets 450,240 optimizer steps. Every window contains 24 observed frames and eight targets.

**Two sets of correction weights.** The 4,113,348-parameter [Dense predictor](../00207-composite/README.md) stays frozen, including its encoder and decoder. At each of 16 locations the gate reads the most recent input code and two predicted codes. It selects two of 20 local experts and weights their corrections with a softmax over the pair. Only the live gate and bank learn. Their 1,236,500 parameters receive the same latent, pixel and load objectives as [vm-00211](../00211-correction/README.md) with the same 0.0003 learning rate and zero weight decay.

Initialize the slow copy to the live parameters. After each optimizer step update every gate and expert weight with the same exponential average.

```text
alpha = 1 − 2^(−1 / 7000) ≈ 0.000099016
slow = slow + alpha × (updated_live − slow)
```

This follows the passive averages in [vm-00196](../00196-returns/README.md). The average uses float64, with float32 snapshots for evaluation. It receives no gradients and never changes the live update. There is no reward signal. Both versions make their own routing decisions and roll forward on their own corrected codes.

**Readings.** The first 20k ticks use assignment 0, one mapping of three shades to the bouncing, orbiting and curving squares. Then assignments 1 and 2 alternate every 500 ticks. The unseen assignments 3–5 recombine familiar shade–motion pairings. Dense had already seen all three training assignments. The first-assignment check asks whether new corrections are retained on top of that base.

Score each of 19 checkpoints with learning disabled, using recordings 1001 and 3001–3003, all six assignments and 128 regular starts. The [detector](../dev/composite_score.py) sees only forecast pixels. A hit needs the correct shade within two pixels of the true center of a square at least half visible. A missed detection counts as a miss. Joint scores require all three squares eligible and correct. Average rates equally over recordings, assignments in a group and checkpoints within a period. The same trajectories recur across assignments and saves. This is a two-seed comparison. The final exam stayed closed.

## Reproduction

Use the project Python environments, an empty local output folder and the original archives. For exact live replication, the training devices must match vm-00212. In PCI order seed 1 used an RTX 3090, seed 2 an RTX 4090. All scored forecasts used the 4090. The versions recorded in the runs are PyTorch 2.14.1+cu130 and CUDA 13.0.

```bash
export DATA="$HOME/data/research/visual-motor-agent"
export PREVIOUS="$DATA/exp_00207" REPLAY="$DATA/exp_00211" LATEST="$DATA/exp_00212"
export MIXED="$DATA/exp_00170" AUTOMATIC="$DATA/exp_00200"
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j2 run
make score
make tables
make check
make media
make trace
make switches
make worlds
make verify
```

`REPLAY` supplies reference metadata and results. No historical examples enter optimization. `LATEST` supplies the previous live controls. The new live checkpoints must reproduce the archived forecasts. The last two archive inputs supply the original world streams and recorded whole-world choices for the continuous movies. Outputs are in `~/data/research/visual-motor-agent/exp_00213/`.

## Checks

All 38 live weight snapshots and both final optimizer states matched vm-00212. An independent calculation followed 15 parameter coordinates per seed across all 450,240 updates. All 570 saved values matched after rounding. The [audit](../dev/slow_check.py) recounted 700,416 regular and 147,456 shuffled forecast frames and matched the scores and routing statistics. A separate recount matched the summary and checked sensitivity to omitting one checkpoint.

For each continuous 20-expert video a separate check compared the decoded movie to the source choices, including 16,000 tile positions (15,264 pairs and 736 blanks during warm-up) and 20,000 expert indicators across the two panels. A second count of changes from the recorded IDs matched the table. The earlier selector's 469 decisions came from the original archive.

A clean export of `exp/vm-00213` matched the recorded source and configuration hashes, passed all 226 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings, continuous choices and movie sources. The summary, all three figures and the four videos matched byte for byte. The two full training runs were not repeated.

## Next

Test whether the frequent changes of pair actually help. On the same saved models, compare normal selection with keeping each tile's pair for eight consecutive observations. Recompute the mixing weights for those two experts each tick. Count changes and score +16 accuracy separately within visits and around switches. Use the trained moving-squares world for accuracy and keep the unrelated worlds as a visual check. This would test a cost of slower switching without a new training run.
