# vm-00212 · Can longer lives replace replay?

**Complete · 2026-12-20.** Source `exp/vm-00212` · [Task 00227](../tasks/00227-latest.md) · [Training](../dev/latest_model.py) · [Forecasts](../dev/latest_eval.py) · [Tables](../dev/latest_tables.py) · [Audit](../dev/latest_check.py) · [Makefile](Makefile)

**A longer life did not make up for removing replay.** On unseen combinations 16 frames ahead, the two-seed average was **17.63% with replay**, **16.40% without it** over 35k–60k and **14.11% without it** over 455k–480k. The frozen predictor alone reached **15.80%**. After matching the original number of training windows with fresh footage, turning the corrections off improved accuracy on average.

**The decline reached the tasks still being trained.** Between the two comparison periods, first-assignment accuracy fell by 2.03 and 2.24 percentage points in the two seeds. Accuracy on the two later assignments fell by 2.37 and 2.52 points. This pattern gives us little reason to blame the decline specifically on forgetting the first task. The correction bank learned only a small advantage there in the first place.

## How does training without replay compare?

Individual accuracy 16 frames ahead, in percent. **Latest** trains only on the newest window. **Replay** is the earlier run with seven history samples per update. **Dense** is the unchanged predictor with all corrections off. For each seed, Replay and both Latest rows average six checkpoints each. The first assignment disappears from fresh footage after 20k ticks. The two later assignments alternate, and the last column tests combinations absent from training.

| Seed and model | First | Later 1 | Later 2 | Later mean | Unseen |
|---|---:|---:|---:|---:|---:|
| 1 · Dense | 14.33 | 15.78 | 17.29 | 16.54 | 16.39 |
| 1 · Replay 35–60k | 16.11 | 16.51 | 18.19 | 17.35 | 17.11 |
| 1 · Latest 35–60k | 15.14 | 15.88 | 17.11 | 16.50 | 16.65 |
| 1 · Latest 455–480k | 13.11 | 13.58 | 14.67 | 14.13 | 14.11 |
| 2 · Dense | 14.40 | 16.11 | 14.66 | 15.39 | 15.21 |
| 2 · Replay 35–60k | 16.42 | 18.78 | 18.08 | 18.43 | 18.15 |
| 2 · Latest 35–60k | 14.79 | 16.52 | 16.66 | 16.59 | 16.16 |
| 2 · Latest 455–480k | 12.56 | 14.07 | 14.06 | 14.07 | 14.10 |

![Individual accuracy on the first, later and unseen combinations at all 19 checkpoints](images/curves.png)

Our criterion for keeping up with Replay was a deficit of at most two points on each of the first, combined later and unseen scores in both seeds. Latest met that criterion at the shorter budget, although it trailed Replay on all six comparisons. The narrowest pass was the unseen score in seed 2, **1.982 points behind**. Leaving out one matched save at a time changed that gap to 1.77–2.12 points. Assignment 1 alone trailed by 2.26 points in that seed.

At the longer budget Latest trailed Replay by 3.00–4.36 points, missing the criterion on all six comparisons. It fell below Dense in every group mean in both seeds. The change from the shorter to the longer budget was negative for all three groups in each of the four recordings in both seeds. On unseen combinations we had asked for a two-point gain from extending training. The scores fell by 2.54 and 2.06 points.

## Did the model learn the first assignment and keep it?

The first column after the seed is the score just before the switch. Differences are in percentage points, calculated before rounding. The plan calls for a two-point gain over Dense at the switch, followed by a loss of at most two points at each late mean.

| Seed | 20k | 20k − Dense | 35–60k − 20k | 455–480k − 20k | Exact 60k | Exact 480k |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 15.84 | 1.51 | -0.70 | -2.73 | 15.31 | 12.56 |
| 2 | 15.12 | 0.72 | -0.32 | -2.56 | 16.24 | 14.33 |

Each seed uses the same 1,521 eligible targets on the first assignment across all four recordings. These are raw counts. The last column follows the subset correct at 20k that Dense missed.

| Seed and endpoint | Hits at 20k | Kept | Lost | New hits | Kept from Dense misses |
|---|---:|---:|---:|---:|---:|
| 1 · 60k | 241 | 196 | 45 | 37 | 24 of 54 |
| 1 · 480k | 241 | 161 | 80 | 30 | 21 of 54 |
| 2 · 60k | 230 | 168 | 62 | 79 | 37 of 74 |
| 2 · 480k | 230 | 158 | 72 | 60 | 34 of 74 |

Neither seed cleared the initial two-point learning target. The first scores held within two points of the switch at the shorter budget, then fell beyond that margin at the longer budget. The original Dense model had already seen all three training assignments. We cannot claim preservation or catastrophic loss of a newly acquired skill from these runs.

Of the switch hits that Dense missed, 44% and 50% survived to 60k. By 480k the fractions were 39% and 46%. For context, the [previous replay runs](../00211-correction/README.md) kept 49 of 80 and 56 of 104 such hits through 60k. Each procedure starts with a different set of switch hits. A hit can also turn into a miss by crossing the two-pixel threshold.

## Matched checkpoints and full-scene forecasts

These are individual scores at the exact checkpoints. The Replay reference has no 480k run.

| Seed and model | First +16 | Later +16 | Unseen +16 |
|---|---:|---:|---:|
| 1 · Replay 60k | 16.43 | 17.49 | 17.40 |
| 1 · Latest 60k | 15.31 | 16.80 | 16.78 |
| 1 · Latest 480k | 12.56 | 13.35 | 14.09 |
| 2 · Replay 60k | 16.63 | 20.09 | 19.26 |
| 2 · Latest 60k | 16.24 | 18.41 | 17.76 |
| 2 · Latest 480k | 14.33 | 16.57 | 15.56 |

The table below returns to the six-save means on unseen combinations. Joint scores require all three squares correct.

| Seed and model | +8 | +16 | +32 | Joint +8 | Joint +16 | Joint +32 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Dense | 53.81 | 16.39 | 2.87 | 17.69 | 0.34 | 0.00 |
| 1 · Replay 35–60k | 55.88 | 17.11 | 2.97 | 20.09 | 0.24 | 0.00 |
| 1 · Latest 35–60k | 54.01 | 16.65 | 2.72 | 18.10 | 0.28 | 0.00 |
| 1 · Latest 455–480k | 50.41 | 14.11 | 2.13 | 16.26 | 0.17 | 0.00 |
| 2 · Dense | 55.85 | 15.21 | 1.95 | 21.03 | 0.54 | 0.00 |
| 2 · Replay 35–60k | 59.69 | 18.15 | 2.96 | 24.94 | 0.97 | 0.02 |
| 2 · Latest 35–60k | 57.36 | 16.16 | 2.34 | 22.85 | 0.47 | 0.00 |
| 2 · Latest 455–480k | 55.60 | 14.10 | 1.80 | 22.07 | 0.54 | 0.00 |

The exact endpoint can make the longer life look better than it typically was. In seed 2, the final unseen score reached 15.56%, just above Dense. Across the last six saves it ranged from 11.94% to 15.91% and averaged 14.10%. The first and later assignments dipped at the same two saves, 460k and 470k. On unseen combinations, even the first eight-frame block lost accuracy in both seeds, before the forecast fed back on itself.

## Do the selected experts matter?

For each endpoint we moved ranked expert pairs among all 16 locations within each forecast block on the unseen combinations. Each of four shuffles preserves every expert’s dispatch count and leaves the two mixing weights at their destination. Each forecast feeds back its own corrected codes, using the schedule recorded from the normal forecast. The last column gives the share of locations receiving a different unordered pair.

| Seed and endpoint | Normal +16 | Shuffled +16 | Difference, points | Pair changed (%) |
|---|---:|---:|---:|---:|
| 1 · 60k | 16.78 | 14.33 | 2.45 | 94.30 |
| 1 · 480k | 14.09 | 6.81 | 7.28 | 85.29 |
| 2 · 60k | 17.76 | 10.62 | 7.13 | 95.37 |
| 2 · 480k | 15.56 | 1.12 | 14.44 | 85.29 |

Normal assignments beat the shuffled alternatives by over two points in every draw. The routing also became more concentrated. Using the exponential of the entropy of expert dispatch frequencies, the effective number of equally used experts fell from 11.93 to 8.94 in seed 1 and from 14.43 to 7.50 in seed 2. Each location still used two of twenty experts. Putting the wrong corrections in the wrong places was increasingly damaging even as the normal corrections became less useful. These data do not identify the cause of the decline.

## What changed

[vm-00211](../00211-correction/README.md) gave each update one current 32-frame window and seven uniform samples from the history so far. The first assignment stopped appearing live at 20k but appeared in over 98% of subsequent updates. Here each update uses exactly one window ending at the current tick. Each 500-frame episode begins with 31 ticks without an update. No window straddles a reset. Adjacent windows overlap by 31 frames and AdamW still carries its running estimates. The removal concerns explicit sampling from memory.

| Per training seed | Replay at 60k | Latest at 60k | Latest at 480k |
|---|---:|---:|---:|
| Episodes | 120 | 120 | 960 |
| Optimizer steps | 56,280 | 56,280 | 450,240 |
| Windows per step | 8 | 1 | 1 |
| Window presentations | 450,240 | 56,280 | 450,240 |
| First assignment examples after 20k | 144,057 or 144,059 | 0 | 0 |

**At 60k** the footage, initialization and update count match. Removing replay also reduces the batch size and changes the gradient statistics, including the load penalty. **At 480k** the number of training windows matches Replay at 60k. The longer run has eight times as many optimizer steps and 840 more episodes. All extra episodes use the two later assignments. This comparison cannot isolate the value of extra computation from the value of fresh footage.

### Model and recordings

The three squares bounce, orbit or follow a curved path. An assignment maps the three motions to the three shades. Episodes 0–39 use assignment 0. Starting at episode 40, assignments 1 and 2 alternate every 500 ticks. We used the same episode indices and generator as the original training run through episode 119, then continued through 959 with no repeats of the episode indices. Assignments 3–5 combine familiar shade–motion pairings in arrangements absent from training.

Each seed starts with the same frozen 60k [Dense predictor](../00207-composite/README.md) as Replay, including its encoder and decoder. A freshly initialized [correction bank](../dev/correction_model.py) starts with zero output. At each of 16 locations, a linear gate reads the latest input code and two predicted codes, chooses two of twenty experts and mixes their changes with softmax weights. The experts each have a 192-wide GELU hidden layer. The gate and bank have 1,236,500 trainable parameters. All 4,113,348 Dense parameters stay fixed. Each update minimizes the same latent and decoded pixel MSE plus the load penalty at 0.0001, using AdamW at 0.0003 with zero weight decay.

The predictor sees 24 frames and predicts eight more. At test time the model advances for four blocks on its own corrected codes with learning off. Each checkpoint uses 128 regular starts on each of recordings 1001 and 3001–3003 under all six assignments. The [detector](../dev/composite_score.py) sees only predicted pixels. A hit requires the right shade within two pixels of the true center of a square at least half visible. A missing detection is a miss. Joint accuracy requires all three squares eligible and correct. We average each recording and assignment equally, then average the saves within each budget. Multiple assignments reuse the same paths. Repeated measurements on two training seeds give an exploratory comparison. The final recording stayed closed.

## Watch the forecasts

[72-second comparison video](/home/user/data/research/visual-motor-agent/exp_00212/videos/latest.mp4) · [Renderer](../dev/latest_media.py)

The nine crossings are the same ones selected from observations in vm-00208. They show seed 1, recording 1001 and unseen assignment 3. The marked center comes from the real trajectory and serves only as a visual guide. Each column uses the same 24 input frames.

![One crossing with the true future, frozen Dense, replay and both no-replay checkpoints](images/latest.png)

## Reproduction

From this directory with the project environments installed, use a fresh output directory and the unchanged vm-00207 and vm-00211 archives. The original run used PyTorch 2.14.1+cu130. PCI card 0 was an RTX 3090 for seed 1, and card 1 an RTX 4090 for seed 2 and all forecasts. On one card set `CARD1=0 CARD2=0 EVALCARD=0` and use `-j1`. Exact forecast checks depend on device and library versions.

```bash
export PREVIOUS="$HOME/data/research/visual-motor-agent/exp_00207"
export REPLAY="$HOME/data/research/visual-motor-agent/exp_00211"
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j2 run
make score
make tables
make check
make media
make verify
```

The training command uses `REPLAY` only to check metadata against the previous experiment. Each new checkpoint stores the gate and expert parameters and the hash of the required Dense checkpoint. Logs, input indices, weights, measurements and video are under `~/data/research/visual-motor-agent/exp_00212/`.

All 218 regression tests passed. The grouped corrector and gradients matched the reference on one window. On each GPU 11 captured steps matched eager updates exactly. The frozen state matched at every save. An independent CPU audit repainted the 960 episodes per seed and verified both video hashes, every window index, the 19 saves and optimizer state. It rescored 350,208 regular, 73,728 shuffled and 138,240 archived reference frames. It checked 24,576 shuffled schedules and the matched target counts. Unchanged schedule replay reproduced every frame on both endpoint interventions. Switching corrections off reproduced the original Dense pixels at the scored horizons.

A clean export of `exp/vm-00212` matched the recorded source and configuration hashes, passed all 218 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings and movie sources. The summary, both figures and the video matched byte for byte. The two full training runs were not repeated.

## Next

Keep one window per step and test a slow average of the gate and expert weights alongside the live weights. Start from the same initialization and update the average after each step with a fixed 7,000-update half-life, following [vm-00196](../00196-returns/README.md). Use the average for evaluation only. The two versions would get exactly the same video and training updates, with no history sampling. Check whether averaging improves the first, current and unseen scores over both the live corrections and Dense. This would test whether the large swings in the live model hide a better long-term prediction.
