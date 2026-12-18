# vm-00193 · Slow weights when worlds recur

**Complete · 2026-12-18.** Source `exp/vm-00193` · [Task 00207](../tasks/00207-cadence.md) · [Makefile](Makefile) · [Training](../dev/cadence.py) · [Scoring](../dev/cadence_eval.py)

**Averaging helped a single predictor remember both worlds when they recurred often enough.** When training switched every 2,000 ticks, the current model located only 0.08% of balls 16 frames ahead after a block of Discs. A moving average with a 7,000-update half-life found 58.78%. After a block of Breakout it found 18.83% of food targets, up from 7.83%. With 20,000-tick blocks every tested average scored zero on balls after Discs.

**I would use frequent mixing and a short average as the reference for both skills.** Switching every tick with a 1,000-update half-life gave 89.04–89.06% ball accuracy and 31.96% food accuracy across the two phases. Its current weights scored 79.17% and 25.98–26.12%. A 7,000-update average scored slightly higher on balls (89.09%) and lower on food (31.46%). These are descriptive means over two training seeds, three late cycles and four recordings. We did not define a combined score. The scheduled retention test compared the two longer block schedules to their own current weights.

![Forecast accuracy after each world for every switching interval and averaging half-life. Fast switching keeps both skills accessible.](images/cadence.png)

## What the switching interval changed

- **Every tick (Tick).** The most recent world made little difference. Half-lives of 1,000 and 7,000 updates gave similar high averages. The two adjacent saves share almost their entire training history.
- **Every 2,000 ticks (Short).** Only H1000 passed the planned retention rule. It improved all four three-cycle averages over Live. Two leads, ball after Discs and food after Discs, became unresolved when we omitted the final cycle. H7000 retained much more of the previous world, but ball accuracy just after Breakout fell from 77.24% to 71.07%. That deficit prevents a pass.
- **Every 20,000 ticks (Long).** H1000 specialized strongly in whichever world was most recent. After Breakout it reached 92.24% on balls, after Discs 38.90% on food. Its scores on the other world were zero in both cases. Averaging across a longer history did not produce a useful shared predictor.

The timing hypothesis has limits. With Short, H7000 ball accuracy after Discs rose from 33.42% to 65.94% to 76.98% across the three cycles. That suggests a longer run would be informative. H100000 failed even under Tick, where the training stream was already mixed. It still carried substantial weight from initialization. The experiment cannot separate that effect from averaging incompatible stages of learning. Whether the ratio of block length to half-life predicts retention remains open. We did not hold that ratio fixed across schedules.

## Reward and activity regulation

**We found no clear advantage to applying the reward pulse immediately.** With Short, accelerating the average at a paddle hit raised ball accuracy after Discs from 58.78% to 66.88%. Delaying each pulse by 512 Breakout updates gave 66.85%. Reward beat H7000 on both ball phases, but all comparisons with the delayed control were unresolved. Both pulse schedules place extra weight on Breakout. The study cannot distinguish a general preference for Breakout from a benefit of similar events near the delayed pulses.

**Activity became more evenly distributed. Prediction gains were inconsistent.** In the supplementary check below, the eight most active units in each transformer feed-forward layer accounted for 32.32% of squared activation under Short and 24.16% under Balance. All planned Balance versus Short accuracy comparisons were unresolved. For H7000 on balls after Discs the mean fell from 58.78% to 47.82%. The change was +2.87 percentage points on seed 1 and −24.79 on seed 2.

![Activity regulation and immediate versus delayed reward, separately for each training seed.](images/controls.png)

### Supplementary activity measurement

The [activity check](../dev/cadence_activity.py) was added before any Balance checkpoint was scored, after six training runs had finished. It measures the first forecast pass of the Live model on the latest 24 observations of all 256 starts in recording 1001 in each world. For every feed-forward layer we computed each hidden unit's root mean square (RMS) activity after GELU over 32,768 token positions, including forecast slots. We then measured the population standard deviation of RMS divided by its mean (CV), and the share of squared activity in the eight largest of 768 units. We averaged these readings equally over layers, worlds, phases and cycles.

| Training seed | Short CV | Balance CV | Short top eight | Balance top eight |
|---|---:|---:|---:|---:|
| 1 | 1.007 | 0.752 | 39.57% | 25.58% |
| 2 | 0.965 | 0.947 | 25.07% | 22.74% |
| Mean | 0.986 | 0.849 | 32.32% | 24.16% |

The average concentration fell in both seeds, more in the first. The check describes which units are active. It does not measure how much each unit contributes to a useful prediction or whether connections were lost.

## What was averaged

The input was a stream of 64 × 64 grey frames from scripted Breakout and moving food and poison discs. The agent watched. Both worlds had their own clock. A paused world resumed at its next frame. Both orders got the same total exposure of 120,000 ticks per world. Seed 1 began in Breakout and seed 2 in Discs, so differences between seeds also include starting order.

Every condition trained the same [Eight model](../dev/latent_wm.py) from scratch. It encodes 24 frames as six grids of 4 × 4 tokens, predicts two future grids in one transformer pass and decodes eight frames. Each task uses the same 4,113,348 parameters. There are no world labels. Each valid tick trains jointly on the newest 32-frame window and seven draws with replacement from complete windows of that world. Both streams warm up for 31 ticks once, giving 239,938 optimizer updates per run. The images and replay indices were generated ahead of time for speed. Each update can only draw from the observed prefix. The four frame and replay hashes match [vm-00187](../00187-rehearsal/README.md).

Live is the model that learns. Each slow copy starts from the same initialization. After an update, it moves a fraction `1 − 2^(-1/H)` toward Live, independently for each parameter, using 64-bit arithmetic. H is the half-life in optimizer updates. Each forecast uses a single copy converted to 32-bit weights, with no switching during evaluation. Live receives no feedback from these copies. With zero fast decay the split into slow and fast leaves the combined weights unchanged, so one trajectory can test several rates. [vm-00190](../00190-fast-consolidation/README.md) decayed the fast changes. Its Constant condition transferred a fraction of the entire surviving fast component before adding the latest update. Its Decay condition transferred nothing.

| Half-life | Gap closed during 2k updates | Gap closed during 20k updates | Initial coefficient after training |
|---:|---:|---:|---:|
| 1,000 | 75.0% | >99.9% | <0.01% |
| 7,000 | 18.0% | 86.2% | <0.01% |
| 20,000 | 6.7% | 50.0% | 0.02% |
| 100,000 | 1.4% | 12.9% | 19.0% |

The gap calculation assumes Live holds still. The last column measures the direct contribution of initialization in the average. The longest half-life has only 2.4 half-lives to settle. A biological time constant cannot be inferred from these rates.

## Two interventions

**Balance** trains a separate pair of models on the Short schedule. Each feed-forward layer tracks a running mean of squared activity per hidden unit after GELU, averaged over tokens and batch, with a half-life of 1,000 updates. Every 100 updates the row of incoming weights and the bias of each hidden unit are multiplied by the same gain. If the unit's RMS activity is below the mean RMS of its layer the gain is above one. Otherwise it is at most one. The log gain is 0.001 times the log of the ratio of layer mean RMS to unit RMS, with that log ratio clipped to ±1. The optimizer moments stay unchanged.

**Reward** follows the Short run with a 7,000-update half-life. On a successful scripted paddle hit it applies the averaging coefficient of 32 updates to that one current weight vector. **Control** delays these pulses by 512 Breakout updates across pauses. It misses four pulses at the end of each seed. There are 1,102 and 1,136 immediate hits. Discs has no eating events. The pulse changes the averaging rate. It does not alter the training objective or teach the model to act.

## Evaluation

We tested the two ends of each cycle finishing at 160k, 200k and 240k ticks. The first checkpoint in a pair precedes the second by one block. Only at the second has the model seen equal amounts of each world. Long can have 20k fewer observations of the other world at the first checkpoint. We group by the world trained last and compare each slow copy with its own Live at exactly matched exposure. Tick's two checkpoints differ by a single update.

Each checkpoint predicts both worlds without learning from the exams. Each forecast starts with 64 observations, uses the latest 24 and rolls its predicted codes forward in blocks of eight through +32. The four public recordings per world are 1001 and 3001–3003 with 256 starts each. The final recording 2001 remains closed. The main measure is the fraction of fully visible active balls or food targets found within two pixels at +16. Missing detections count as misses. Each recording and cycle receives equal weight. The same starts recur across conditions.

A lead needs a gain of at least three percentage points on both seeds in at least three common recordings after averaging the three cycles. Reverse for a deficit. Otherwise the difference is unresolved. The retention rule needs a lead on at least one world after training on the other, with no detected deficit on either world at either phase. Reward needs a lead on ball after Discs against both H7000 and Control, with no detected deficit elsewhere. These are exploratory comparisons with two seeds. An unresolved comparison cannot establish equivalence.

## Accuracy at +16 across the three cycles

Each percentage is the share of targets within two pixels. Ball after Discs and food after Breakout measure retention after visiting the other world. H is the averaging half-life in optimizer updates.

| Schedule | Weights | Ball after Breakout | Ball after Discs | Food after Discs | Food after Breakout |
| --- | --- | ---: | ---: | ---: | ---: |
| Tick | Live | 79.17 | 79.17 | 26.12 | 25.98 |
| Tick | H1000 | 89.04 | 89.06 | 31.96 | 31.96 |
| Tick | H7000 | 89.09 | 89.09 | 31.46 | 31.46 |
| Tick | H20000 | 80.40 | 80.40 | 21.27 | 21.27 |
| Tick | H100000 | 0.00 | 0.00 | 1.81 | 1.80 |
| Short | Live | 77.24 | 0.08 | 21.29 | 7.83 |
| Short | H1000 | 84.02 | 16.32 | 25.77 | 14.10 |
| Short | H7000 | 71.07 | 58.78 | 20.31 | 18.83 |
| Short | H20000 | 32.59 | 29.90 | 9.78 | 9.68 |
| Short | H100000 | 0.00 | 0.00 | 1.36 | 1.40 |
| Short | Reward | 77.29 | 66.88 | 20.23 | 18.25 |
| Short | Control | 77.37 | 66.85 | 20.23 | 18.35 |
| Long | Live | 84.50 | 0.00 | 31.40 | 0.01 |
| Long | H1000 | 92.24 | 0.00 | 38.90 | 0.00 |
| Long | H7000 | 79.83 | 0.00 | 33.51 | 0.00 |
| Long | H20000 | 0.71 | 0.00 | 17.57 | 0.45 |
| Long | H100000 | 0.00 | 0.00 | 1.75 | 1.68 |
| Balance | Live | 75.36 | 0.18 | 21.05 | 8.42 |
| Balance | H1000 | 84.83 | 10.00 | 25.90 | 15.32 |
| Balance | H7000 | 64.25 | 47.82 | 20.23 | 19.22 |
| Balance | H20000 | 36.86 | 32.79 | 11.98 | 11.52 |
| Balance | H100000 | 0.00 | 0.00 | 1.21 | 1.19 |

## Stability of the comparisons

Each cell shows the paired decision at +16 and how many of the three omissions of one cycle left it unchanged. A plus means ahead, a minus means behind and a dot means unresolved.

| Comparison | Ball after Breakout | Ball after Discs | Food after Discs | Food after Breakout |
| --- | --- | --- | --- | --- |
| Short H1000 minus Short Live | + 3/3 | + 2/3 | + 2/3 | + 3/3 |
| Short H7000 minus Short Live | − 2/3 | + 3/3 | · 3/3 | + 3/3 |
| Short H20000 minus Short Live | − 3/3 | + 3/3 | − 3/3 | · 3/3 |
| Short H100000 minus Short Live | − 3/3 | · 3/3 | − 3/3 | · 3/3 |
| Long H1000 minus Long Live | + 3/3 | · 3/3 | + 3/3 | · 3/3 |
| Long H7000 minus Long Live | − 1/3 | · 3/3 | · 3/3 | · 3/3 |
| Long H20000 minus Long Live | − 3/3 | · 3/3 | − 3/3 | · 3/3 |
| Long H100000 minus Long Live | − 3/3 | · 3/3 | − 3/3 | · 3/3 |
| Balance Live minus Short Live | · 3/3 | · 3/3 | · 3/3 | · 3/3 |
| Balance H7000 minus Short H7000 | · 3/3 | · 3/3 | · 3/3 | · 3/3 |
| Short Reward minus Short Control | · 3/3 | · 3/3 | · 3/3 | · 3/3 |
| Short Reward minus Short H7000 | + 2/3 | + 3/3 | · 3/3 | · 3/3 |
| Short Live minus Tick Live | · 3/3 | − 3/3 | · 3/3 | − 3/3 |
| Short H1000 minus Tick Live | · 3/3 | − 3/3 | · 3/3 | − 2/3 |
| Short H7000 minus Tick Live | · 1/3 | − 3/3 | · 3/3 | · 3/3 |
| Long Live minus Tick Live | · 3/3 | − 3/3 | · 3/3 | − 3/3 |
| Long H1000 minus Tick Live | + 3/3 | − 3/3 | + 3/3 | − 3/3 |
| Long H7000 minus Tick Live | · 3/3 | − 3/3 | + 3/3 | − 3/3 |

## Scores by seed and cycle

These are percentages on the world visited immediately before the last one. Seeds average over cycles and recordings. Each cycle column averages its two seeds and four recordings. The last four columns cover the same starts at other horizons, missing detections at +16 and the alternate centre reader at +16 on food. See the archived tables for all phases and weights.

### Breakout after Discs

| Schedule | Weights | Seed 1 | Seed 2 | 160k | 200k | 240k | +8 | +32 | Missing | Centre |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tick | Live | 80.03 | 78.32 | 74.75 | 78.51 | 84.26 | 89.53 | 48.78 | 9.34 | — |
| Tick | H1000 | 89.17 | 88.94 | 86.73 | 89.40 | 91.04 | 93.68 | 70.30 | 6.54 | — |
| Tick | H7000 | 89.57 | 88.61 | 86.53 | 89.80 | 90.94 | 93.46 | 70.99 | 6.67 | — |
| Short | Live | 0.17 | 0.00 | 0.00 | 0.00 | 0.25 | 0.65 | 0.02 | 99.82 | — |
| Short | H1000 | 21.82 | 10.83 | 1.34 | 11.68 | 35.94 | 19.52 | 6.95 | 77.19 | — |
| Short | H7000 | 65.81 | 51.75 | 33.42 | 65.94 | 76.98 | 64.52 | 35.99 | 31.72 | — |
| Short | Reward | 74.19 | 59.57 | 46.38 | 72.82 | 81.43 | 73.00 | 43.08 | 24.29 | — |
| Short | Control | 74.06 | 59.64 | 46.48 | 72.77 | 81.28 | 72.98 | 42.93 | 24.32 | — |
| Long | Live | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 99.98 | — |
| Long | H1000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 99.97 | — |
| Balance | Live | 0.36 | 0.00 | 0.05 | 0.00 | 0.49 | 1.63 | 0.02 | 99.36 | — |
| Balance | H7000 | 68.68 | 26.96 | 25.64 | 48.17 | 69.65 | 56.04 | 30.81 | 44.09 | — |

### Discs after Breakout

| Schedule | Weights | Seed 1 | Seed 2 | 160k | 200k | 240k | +8 | +32 | Missing | Centre |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tick | Live | 21.92 | 30.03 | 23.17 | 26.22 | 28.54 | 67.14 | 3.81 | 5.33 | 26.03 |
| Tick | H1000 | 26.89 | 37.03 | 29.27 | 31.67 | 34.94 | 72.84 | 5.05 | 4.09 | 31.97 |
| Tick | H7000 | 26.19 | 36.74 | 27.05 | 31.86 | 35.47 | 72.46 | 4.93 | 3.08 | 31.36 |
| Short | Live | 12.81 | 2.85 | 4.47 | 8.81 | 10.21 | 32.28 | 0.87 | 46.91 | 7.62 |
| Short | H1000 | 17.92 | 10.27 | 8.79 | 16.02 | 17.48 | 48.35 | 1.61 | 21.69 | 13.55 |
| Short | H7000 | 22.57 | 15.09 | 14.33 | 19.02 | 23.14 | 59.16 | 2.64 | 7.12 | 18.82 |
| Short | Reward | 22.01 | 14.50 | 13.18 | 18.95 | 22.63 | 57.70 | 2.49 | 8.75 | 18.07 |
| Short | Control | 22.15 | 14.55 | 13.26 | 19.02 | 22.78 | 57.71 | 2.47 | 8.75 | 18.10 |
| Long | Live | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 | 0.00 | 99.83 | 0.01 |
| Long | H1000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 99.82 | 0.00 |
| Balance | Live | 12.99 | 3.86 | 4.69 | 9.55 | 11.04 | 34.71 | 1.13 | 33.22 | 8.32 |
| Balance | H7000 | 24.04 | 14.40 | 13.40 | 20.21 | 24.05 | 56.68 | 2.52 | 8.76 | 18.67 |


## Reproduction

Run from this directory in the source tag. Use a fresh local output directory. The checks need the archived stream metadata from vm-00187 and the open recording hashes from vm-00170. The defaults look in `~/data/research/visual-motor-agent`. Set `PYTHON` to an absolute path to the CPU interpreter and `TORCH` to the CUDA interpreter if the defaults differ.

```sh
OUT=$(mktemp -d /tmp/vm193.XXXXXXXX)
export OUT
make test
make -j4 tapes
make check-tapes
make CARD=0 parity
make CARD=0 train
make -j8 THREADS=4 score
make THREADS=4 tables check media activity
```

During production, scoring followed atomic checkpoints with `FOLLOW=1` while the GPU ran each training job in sequence. The training code uses deterministic PyTorch operations, capturable fused AdamW without weight decay at learning rate 0.0003, and CUDA graphs after five direct updates. It omits the unused per-tick diagnostic forecast. A direct CPU test compares the training objective and gradients with Eight. A deterministic GPU test checks direct and captured updates through the first activity adjustment. This implementation changes the numerical path relative to historical runs, so Tick is retrained as the reference.

The archive in `~/data/research/visual-motor-agent/exp_00193/` holds inputs, event logs, weights, optimizers, per-object readings, tables, decisions and the video in `videos/cadence.mp4`. The [rendering script](../dev/cadence_media.py) also produces the two charts. The movie uses training seed 1 at the final pair of checkpoints and four fixed starts per world from recording 1001. It compares the true scene, Tick Live, Short Live and H7000, and Long Live and H7000.

## Verification and next steps

All eight runs completed 239,938 updates each. The [training checks](../dev/cadence_check.py) verified initial weights, causal draws, update order, pulses, all 264 forecast checkpoints, optimizer steps and final weight copies. A separate [recount](../dev/cadence_recount.py) checked 2,112 per-recording results, 432 comparisons and endpoints, 1,296 omissions, eight retention decisions and the reward rule. The results come from one RTX 3090 with PyTorch 2.14.1+cu130. The initial GPU parity check with nondeterministic kernels showed small numerical differences. The deterministic test and all production runs used deterministic algorithms and a fixed cuBLAS workspace configuration.

For one predictor I would keep Tick with H1000 as the reference. For a stream that can return only every few thousand ticks, test a midrange half-life between 1,000 and 7,000 and compare the same phase scores over longer training. A useful control for the reward effect is to spread the extra transfer evenly across Breakout updates with the same cumulative log retention. To separate starting order from seed, run each seed in the opposite order as well.
