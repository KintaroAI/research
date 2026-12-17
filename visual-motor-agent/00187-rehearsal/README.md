# vm-00187 · Replaying an earlier world after a switch

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00201](../tasks/00201-rehearsal.md) · [Makefile](Makefile) · [Training](../dev/rehearsal.py) · [Evaluation](../dev/rehearsal_eval.py)

**Switching worlds erased almost all measured accuracy on the first world unless training kept returning to it.** A little replay helped far more for food than for the ball. We tested both orders of the same worlds. The table shows how often the model located the original target within two pixels, 16 frames into a forecast.

| First world → second world | At switch | 0% replay | 1% replay | 5% replay | 10% replay |
|---|---|---|---|---|---|
| Discs → Breakout, food | 34.23% | 0.00% | 9.73% | 17.74% | 23.42% |
| Breakout → Discs, ball | 84.90% | 0.02% | 0.01% | 0.08% | 7.34% |

The first numeric column uses the frozen 120k model. Replay columns average six later saves. At +16 all four rates in both orders remained below the switch score on both seeds. Without replay from the first world the model hit **0 of 24,576 food targets** and **2 of 12,120 balls** after the switch. These counts include repeated readings of the same exam starts at different saves.

**The smallest tested rate to improve on zero without a measured deficit on the new world was 1% with Discs first and 10% with Breakout first.** Both minima held when leaving out any one save. Only 10% met the rule in both directions on the full +16 comparison. It met that joint rule in four of six omissions, losing it when we left out 220k or 240k. It carried a cost when learning Breakout, especially at +32. We would keep the two orders separate when choosing a rate.

## Training

What part of a previously learned forecast survives 120k ticks in a different world? In [vm-00170](../00170-two-worlds/README.md) training on Discs after Breakout had largely erased ball tracking by the first check. Here we repeat that order and reverse it, adding three levels of rehearsal. We use the same unmasked, single-pass Eight architecture throughout. A script plays Breakout and the model watches. The two worlds never share a training window.

We trained four prefixes of 120k ticks, one for each first world and seed. We saved the actual images, weights, two AdamW states and random generator states at the switch. Each prefix yielded four continuations of 120k new ticks in the other world, all starting from the same saved state. The first world stopped advancing. We call the prefix Court or Discs and append the replay percentage for a continuation. For example, Court5 watches Breakout first and then Discs with 5% Breakout rehearsal.

**What 0% means.** Starting with tick 32 of each world, every update trains on that world’s latest 32-frame window and seven replay windows. At 0% all seven come from the current world, uniformly sampled from available windows including the latest one. The experiment never disables replay within the active world. Each phase has 119,969 updates. Switching does not reset the optimizers.

For the second phase we reserved 0, 8,397, 41,989 or 83,978 of the 839,783 replay slots for uniformly sampled windows from the first world. These are 0%, 1%, 5% and 10% rounded down once per run. A 10% rate therefore uses about 8.75% of all training examples from the first world. Smaller selections are subsets of larger ones and share the same old windows. Every branch draws the same base current-world windows before replacement. The newest window always stays in the batch. Rates change the mix of examples at fixed training cost in updates.

We scored both worlds at total ticks 140k, 160k, 180k, 200k, 220k and 240k. The first reading comes after 20k ticks in the new world. We cannot tell exactly when forgetting occurred or how quickly the original skill could be relearned. The Before rows use the same single 120k score for every comparison, including every omission. The endpoint is at 240k.

The model sees only 64 × 64 grey frames. One encoder maps 24 real frames to six grids, each representing four frames. A six-layer transformer predicts two new grids in one pass. The decoder renders eight frames. We repeat with the predicted grids until we have a continuous 100-frame forecast. Inference is deterministic, with no new observations, actions or weight changes. The predictor has 2,699,200 parameters, the encoder 707,104 and the decoder 707,044.

## How to read the results

We use four open recordings per world (1001 and 3001–3003), with 256 fixed starts each. We present 64 observations and use the final 24. The final exam, 2001, stays closed. Each Discs start has two food targets. Only fully visible active balls count on the court. At +16 there are 2,048 food targets and 1,010 eligible balls across the four recordings per model, seed and checkpoint. A hit requires a detection within two pixels. Missing objects count as misses.

**+16 is primary.** For each training seed and recording we average over the six comparison saves. A lead requires a gain of at least three percentage points on both seeds in at least three common recordings. Reverse the rule for a deficit. “Unclear” means unresolved. It cannot establish equivalence. The two seed columns give +16 differences in percentage points, first model minus second. The fraction after each decision counts how many of the six paired checkpoint omissions keep that decision. +8 and +32 use the same rule. Two seeds give exploratory results.

Position and detection tables use percentages. We weight recordings and seeds equally. The first five horizon columns average the comparison saves and the last two use the endpoint alone. Checkpoint rows include the main +16 scores and any additional leads or deficits. Centre uses the alternate food reader. The secondary targets are poison on Discs and the paddle on Breakout. Missing columns give the share with no detection. Image RMSE uses the entire frame on grey levels from 0 to 255.

## Breakout first, then Discs

At +16 the old ball score stayed below 0.1% on average through 5% replay. At 10% it reached 7.34%, an improvement over zero on both seeds that still left a **77.56-point gap** from the switch. Accuracy rose from 4.85% at the first check to 13.66% at the last. This is evidence of some recovery during continued training. It cannot establish that the model continuously retained those forecasts.

**The paddle and ball tell different stories.** At 5% replay the model placed the paddle correctly 78.28% of the time but missed the ball detection entirely 96.80% of the time. Even at 10% the image reader could not find the ball for 84.37% of eligible targets. A recognizable court can hide a poor ball forecast.

On the new Discs stream, food accuracy at +16 averaged 22.25% with zero court replay and 21.17% with 10%. The two changes were −0.71 and −1.45 points. No rate produced a resolved deficit on food. At +32 none of the rates produced a resolved improvement over zero on the original ball task.

| World | Replay | +8 | +16 | +32 | +64 | +100 | Final +16 | Final +32 |
|---|---|---|---|---|---|---|---|---|
| Breakout | Before | 93.13 | 84.90 | 54.34 | 19.51 | 7.66 | — | — |
| Breakout | 0% | 0.01 | 0.02 | 0.06 | 0.03 | 0.05 | 0.00 | 0.20 |
| Breakout | 1% | 0.02 | 0.01 | 0.01 | 0.04 | 0.18 | 0.00 | 0.00 |
| Breakout | 5% | 0.60 | 0.08 | 0.06 | 0.01 | 0.18 | 0.35 | 0.15 |
| Breakout | 10% | 16.80 | 7.34 | 2.24 | 0.62 | 0.40 | 13.66 | 4.13 |
| Discs | 0% | 60.49 | 22.25 | 3.16 | 0.50 | 0.41 | 30.71 | 4.44 |
| Discs | 1% | 60.18 | 22.10 | 3.14 | 0.63 | 0.45 | 30.66 | 4.69 |
| Discs | 5% | 59.72 | 20.91 | 3.14 | 0.52 | 0.42 | 28.56 | 4.66 |
| Discs | 10% | 59.94 | 21.17 | 3.19 | 0.52 | 0.38 | 30.03 | 4.66 |

![Both worlds for each training seed after starting on Breakout.](images/court_first.png)

### Paired comparisons

| Reader | Comparison | +16 seed 1 | +16 seed 2 | +16 | +8 | +32 |
|---|---|---|---|---|---|---|
| Ball | 0% vs Before | -81.65 | -88.11 | behind 6/6 | behind 6/6 | behind 6/6 |
| Ball | 1% vs Before | -81.68 | -88.10 | behind 6/6 | behind 6/6 | behind 6/6 |
| Ball | 1% vs 0% | -0.03 | +0.02 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | 5% vs Before | -81.58 | -88.05 | behind 6/6 | behind 6/6 | behind 6/6 |
| Ball | 5% vs 0% | +0.07 | +0.07 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | 10% vs Before | -75.77 | -79.34 | behind 6/6 | behind 6/6 | behind 6/6 |
| Ball | 10% vs 0% | +5.87 | +8.78 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Food | 1% vs 0% | +0.28 | -0.56 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Centre | 1% vs 0% | +0.02 | -0.18 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Food | 5% vs 0% | -0.98 | -1.69 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Centre | 5% vs 0% | -0.94 | -1.39 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Food | 10% vs 0% | -0.71 | -1.45 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Centre | 10% vs 0% | -0.90 | -1.04 | unclear 6/6 | unclear 6/6 | unclear 6/6 |

### Checkpoint means (%)

| Reader | Replay | 140k | 160k | 180k | 200k | 220k | 240k |
|---|---|---|---|---|---|---|---|
| Ball +8 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 |
| Ball +8 | 1% | 0.05 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 |
| Ball +8 | 5% | 0.20 | 0.20 | 0.20 | 0.30 | 0.30 | 2.38 |
| Ball +8 | 10% | 13.30 | 9.81 | 14.47 | 15.14 | 19.96 | 28.11 |
| Ball +16 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 | 0.00 |
| Ball +16 | 1% | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 |
| Ball +16 | 5% | 0.00 | 0.00 | 0.00 | 0.10 | 0.05 | 0.35 |
| Ball +16 | 10% | 4.85 | 3.37 | 6.04 | 5.79 | 10.34 | 13.66 |
| Ball +32 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.15 | 0.20 |
| Ball +32 | 1% | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 | 0.00 |
| Ball +32 | 5% | 0.00 | 0.05 | 0.15 | 0.00 | 0.00 | 0.15 |
| Ball +32 | 10% | 0.79 | 1.04 | 1.44 | 1.64 | 4.37 | 4.13 |
| Food +16 | 0% | 7.23 | 15.01 | 23.22 | 27.91 | 29.39 | 30.71 |
| Food +16 | 1% | 6.79 | 16.48 | 22.39 | 26.66 | 29.64 | 30.66 |
| Food +16 | 5% | 7.64 | 15.33 | 21.34 | 26.10 | 26.46 | 28.56 |
| Food +16 | 10% | 6.98 | 16.14 | 20.02 | 25.68 | 28.15 | 30.03 |

### Detection and image error at +16

| World | Replay | Food centre | Primary missing | Poison or paddle | Secondary missing | Image RMSE |
|---|---|---|---|---|---|---|
| Breakout | Before | — | 6.44 | 96.58 | 0.93 | 7.41 |
| Breakout | 0% | — | 99.69 | 0.00 | 100.00 | 26.37 |
| Breakout | 1% | — | 96.74 | 39.23 | 10.86 | 12.51 |
| Breakout | 5% | — | 96.80 | 78.28 | 2.88 | 9.98 |
| Breakout | 10% | — | 84.37 | 89.08 | 1.61 | 9.29 |
| Discs | 0% | 22.03 | 9.17 | 35.73 | 5.68 | 24.11 |
| Discs | 1% | 21.94 | 9.36 | 35.23 | 5.71 | 24.16 |
| Discs | 5% | 20.86 | 8.88 | 34.94 | 5.69 | 24.25 |
| Discs | 10% | 21.05 | 9.44 | 34.71 | 5.90 | 24.20 |

## Discs first, then Breakout

With 1% old-world replay the food score reached 9.73% at +16 compared with zero without it. This left a **24.50-point gap** from the switch. Every positive rate improved on zero at +16 and +8. The alternate disc centre reader agreed. At 10%, food accuracy reached 23.42%, still 10.81 points below the switch. No rate showed a resolved improvement over zero at +32, where even the pre-switch model scored just 5.62%.

**The new ball task suffered at the highest rate.** At 1% replay the two +16 changes were −0.20 and −0.69 points. At 10% they were −3.45 and −3.33. Only two recordings met the three-point deficit rule on both seeds at 10%. Leaving out 220k or 240k made the deficit clear. The difference was larger early in training. At 140k the 10% branch scored 57.77% versus 63.66% without rehearsal, narrowing at 240k to 87.67% versus 89.15%.

At +32, learning Breakout with 10% disc replay gave 50.52% ball accuracy versus 55.18% with zero. This deficit survived all omissions except 180k. No other paired decision in either order changed under omission apart from the +16 and +32 ball comparisons at 10% disc replay. The full +16 rule determines the minimum rates above. It does not guarantee cost-free transfer.

| World | Replay | +8 | +16 | +32 | +64 | +100 | Final +16 | Final +32 |
|---|---|---|---|---|---|---|---|---|
| Discs | Before | 75.98 | 34.23 | 5.62 | 0.66 | 0.66 | — | — |
| Discs | 0% | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 |
| Discs | 1% | 40.16 | 9.73 | 1.17 | 0.21 | 0.08 | 8.59 | 1.42 |
| Discs | 5% | 55.91 | 17.74 | 2.71 | 0.55 | 0.37 | 17.87 | 2.39 |
| Discs | 10% | 63.63 | 23.42 | 3.19 | 0.53 | 0.42 | 23.95 | 3.10 |
| Breakout | 0% | 91.77 | 82.43 | 55.18 | 21.76 | 9.07 | 89.15 | 65.13 |
| Breakout | 1% | 91.30 | 81.99 | 54.21 | 21.25 | 9.16 | 89.70 | 65.18 |
| Breakout | 5% | 90.59 | 80.33 | 51.34 | 19.26 | 8.10 | 88.41 | 65.03 |
| Breakout | 10% | 90.35 | 79.04 | 50.52 | 19.48 | 8.42 | 87.67 | 62.24 |

![Both worlds for each training seed after starting on Discs.](images/discs_first.png)

### Paired comparisons

| Reader | Comparison | +16 seed 1 | +16 seed 2 | +16 | +8 | +32 |
|---|---|---|---|---|---|---|
| Food | 0% vs Before | -34.08 | -34.38 | behind 6/6 | behind 6/6 | behind 6/6 |
| Centre | 0% vs Before | -34.96 | -34.47 | behind 6/6 | behind 6/6 | behind 6/6 |
| Food | 1% vs Before | -23.40 | -25.60 | behind 6/6 | behind 6/6 | behind 6/6 |
| Centre | 1% vs Before | -24.36 | -25.63 | behind 6/6 | behind 6/6 | behind 6/6 |
| Food | 1% vs 0% | +10.69 | +8.77 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Centre | 1% vs 0% | +10.60 | +8.84 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Food | 5% vs Before | -15.51 | -17.46 | behind 6/6 | behind 6/6 | unclear 6/6 |
| Centre | 5% vs Before | -16.71 | -17.99 | behind 6/6 | behind 6/6 | unclear 6/6 |
| Food | 5% vs 0% | +18.57 | +16.91 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Centre | 5% vs 0% | +18.25 | +16.49 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Food | 10% vs Before | -10.13 | -11.48 | behind 6/6 | behind 6/6 | unclear 6/6 |
| Centre | 10% vs Before | -11.34 | -11.64 | behind 6/6 | behind 6/6 | unclear 6/6 |
| Food | 10% vs 0% | +23.95 | +22.89 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Centre | 10% vs 0% | +23.62 | +22.84 | ahead 6/6 | ahead 6/6 | unclear 6/6 |
| Ball | 1% vs 0% | -0.20 | -0.69 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | 5% vs 0% | -1.49 | -2.71 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | 10% vs 0% | -3.45 | -3.33 | unclear 4/6 | unclear 6/6 | behind 5/6 |

### Checkpoint means (%)

| Reader | Replay | 140k | 160k | 180k | 200k | 220k | 240k |
|---|---|---|---|---|---|---|---|
| Food +8 | 0% | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Food +8 | 1% | 44.34 | 39.38 | 39.21 | 39.18 | 40.36 | 38.48 |
| Food +8 | 5% | 56.35 | 55.42 | 52.69 | 57.28 | 56.98 | 56.74 |
| Food +8 | 10% | 61.25 | 64.72 | 63.01 | 63.92 | 63.60 | 65.26 |
| Food +16 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Food +16 | 1% | 12.33 | 9.20 | 9.84 | 8.84 | 9.57 | 8.59 |
| Food +16 | 5% | 18.68 | 17.92 | 16.02 | 18.14 | 17.82 | 17.87 |
| Food +16 | 10% | 22.92 | 24.07 | 23.07 | 24.05 | 22.46 | 23.95 |
| Food +32 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Food +32 | 1% | 1.54 | 1.25 | 1.15 | 0.83 | 0.83 | 1.42 |
| Centre +8 | 0% | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Centre +8 | 1% | 43.82 | 39.55 | 38.87 | 38.99 | 40.11 | 38.50 |
| Centre +8 | 5% | 56.76 | 56.18 | 52.71 | 57.13 | 57.37 | 56.59 |
| Centre +8 | 10% | 61.60 | 64.70 | 63.35 | 64.58 | 63.57 | 65.16 |
| Centre +16 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Centre +16 | 1% | 12.13 | 9.42 | 9.94 | 8.81 | 9.23 | 8.79 |
| Centre +16 | 5% | 18.38 | 17.65 | 15.72 | 17.92 | 17.29 | 17.26 |
| Centre +16 | 10% | 22.78 | 23.71 | 22.56 | 23.88 | 22.39 | 24.05 |
| Centre +32 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Centre +32 | 1% | 1.37 | 1.32 | 1.12 | 0.90 | 0.90 | 1.34 |
| Ball +16 | 0% | 63.66 | 79.50 | 85.49 | 87.67 | 89.11 | 89.15 |
| Ball +16 | 1% | 61.08 | 80.25 | 84.16 | 88.01 | 88.71 | 89.70 |
| Ball +16 | 5% | 59.00 | 78.71 | 81.33 | 86.19 | 88.36 | 88.41 |
| Ball +16 | 10% | 57.77 | 75.19 | 79.26 | 86.24 | 88.12 | 87.67 |
| Ball +32 | 0% | 33.04 | 51.65 | 56.68 | 60.65 | 63.94 | 65.13 |
| Ball +32 | 10% | 30.10 | 45.41 | 46.83 | 57.73 | 60.80 | 62.24 |

### Detection and image error at +16

| World | Replay | Food centre | Primary missing | Poison or paddle | Secondary missing | Image RMSE |
|---|---|---|---|---|---|---|
| Discs | Before | 34.72 | 3.27 | 53.59 | 2.00 | 21.30 |
| Discs | 0% | 0.00 | 99.88 | 0.28 | 86.67 | 36.90 |
| Discs | 1% | 9.72 | 23.70 | 14.58 | 17.61 | 25.96 |
| Discs | 5% | 17.37 | 9.36 | 30.82 | 6.97 | 23.94 |
| Discs | 10% | 23.23 | 6.58 | 38.83 | 4.20 | 23.00 |
| Breakout | 0% | — | 6.88 | 96.72 | 1.22 | 7.50 |
| Breakout | 1% | — | 7.35 | 96.50 | 1.23 | 7.56 |
| Breakout | 5% | — | 8.18 | 96.43 | 1.23 | 7.66 |
| Breakout | 10% | — | 8.77 | 96.41 | 1.27 | 7.70 |

## Cost and checks

Seed 1 used an RTX 3090 and seed 2 an RTX 4090. Both orders ran together on each card. Prefixes are counted once and each continuation row times just the second world. Times come from the last training log entry and exclude evaluation.

| New run | Seed 1 minutes | Seed 2 minutes |
|---|---|---|
| Court | 51.4 | 51.1 |
| Court0 | 52.6 | 51.4 |
| Court1 | 53.0 | 51.9 |
| Court5 | 52.8 | 52.3 |
| Court10 | 53.0 | 52.1 |
| Discs | 51.4 | 51.1 |
| Discs0 | 52.8 | 52.1 |
| Discs1 | 52.8 | 51.8 |
| Discs5 | 52.7 | 51.9 |
| Discs10 | 52.8 | 52.1 |

All 16 continuations matched the initial tensors of their respective switch checkpoints. Each switch contained both optimizer states at update 119,969. We checked the hashes of the recorded images, base replay draws, saved switch and replacement schedules. An independent reconstruction confirmed the counts, nesting and window starts for all four rates. The CPU test compares a restored zero-rehearsal run with uninterrupted training including optimizer states. The continuations save weights only after resumption, so we cannot independently compare their later GPU optimizer tensors. An independent reading recounted 784 records, 90 decisions and 540 paired omissions.

## Next

Keep zero first-world replay as the baseline for a direct test of whether slow and fast weights can preserve a skill while the stream changes. The 10% branch provides a useful external benchmark on the old ball task. To isolate learning from the latest window, hold the world fixed and vary the number of replay windows per step. Removing current-world replay and changing the consolidation rule together would confound their effects.

## Reproduction

Use the project environments, a fresh `OUT` and the archived vm-00170
recordings and stream hashes under `MIXED`.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00187"
make test
make -j2 train
make -j2 score
make tables
make check
make media
```

The training command above uses one job per card. To match the original two jobs per card, replace `make -j2 train` with the commands below. Start with a fresh output directory in either case. Each group finishes before the next begins.

```sh
make -j4 Court_s1 Court_s2 Discs_s1 Discs_s2
for rate in 0 1 5 10
do
    make -j4 "Court${rate}_s1" "Court${rate}_s2" "Discs${rate}_s1" "Discs${rate}_s2" || break
done
```

Individual branch targets require their completed prefix. For example,
`make Court_s1` creates the prefix for `make Court5_s1`. Read them with
`make score_Court_s1` and `make score_Court5_s1`.

Checkpoints, switch states, replay schedules and scores were archived under
`~/data/research/visual-motor-agent/exp_00187/`. The four movies in
`videos/` are named by training order and tested world, such as
`court_first_discs.mp4`. The first-world movie also shows the checkpoint
at the switch.

The [independent check](../dev/rehearsal_check.py) recounts the saved scores. The file `tables.md` includes checkpoint scores for the primary objects at +8, +16 and +32. The full breakdown by seed, offset and checkpoint is in `worlds.npz`. The file `decisions.json` holds recording differences and omission decisions. [The media script](../dev/rehearsal_media.py) makes the charts in `images/` and the movies in `videos/` under `OUT`. Each movie uses four fixed starts from recording 3001 with both training seeds shown together.
