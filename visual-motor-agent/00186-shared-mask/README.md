# vm-00186 · Training one masked model on both worlds

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00200](../tasks/00200-shared-mask.md) · [Makefile](Makefile) · [Training](../dev/rehearsal.py) · [Evaluation](../dev/rehearsal_eval.py)

**A single masked predictor learned both worlds. The benefit from masking remains uncertain.** At +16, Shared found 31.42% of food and 83.12% of balls. Training the same architecture without masking gave 25.72% and 80.67%. Almost all the gain came from seed 1. The planned test needed a lead in both worlds and found one in neither.

## Training

Can the [masking rule](../00180-long-mask/README.md) help when one set of weights has to represent two worlds? Shared and [Mixed](../00170-two-worlds/README.md) alternate observations for 240k ticks, starting with the scripted Breakout court and then the renewing discs. They share an encoder, predictor, decoder and two AdamW optimizers across the worlds. Each world keeps its own frame history and replay draws. No world label reaches the model. At each tick after the active world has filled its 32-frame window, one update uses the latest window and seven uniformly sampled windows from that same stream, including the possibility of drawing the newest again. Each world contributes 119,969 updates.

- **Mixed** is the existing unmasked model from vm-00170. It matches Shared in total updates and exposure to both worlds.
- **Shared** independently zeros each of the 96 observed spatial tokens with probability 1/16 for the transformer and its residual input during training. Reconstruction, targets and inference remain clean.
- **Mask** uses two independent models from vm-00180, one per world, each with the same mask rule. Each contributes the first 120k ticks of its run. Exposure to the world being scored matches Shared, which has twice the total updates of one Mask model.

We compare 140k through 240k alternating ticks in steps of 20k against 70k through 120k ticks in steps of 10k for each separate model. The checkpoint labels below give ticks **per world**. Final uses 120k per world.

The model sees only 64 × 64 grey frames. One encoder maps 24 real frames to six grids, each representing four frames. A six-layer transformer predicts two new grids in one pass. The decoder renders eight frames. We repeat with the predicted grids until we have a continuous 100-frame forecast. Inference is deterministic, with no new observations, actions or weight changes. The predictor has 2,699,200 parameters, the encoder 707,104 and the decoder 707,044.

## How to read the results

We use four open recordings per world (1001 and 3001–3003), with 256 fixed starts each. We present 64 observations and use the final 24. The final exam, 2001, stays closed. Each Discs start has two food targets. Only fully visible active balls count on the court. At +16 there are 2,048 food targets and 1,010 eligible balls across the four recordings per model, seed and checkpoint. A hit requires a detection within two pixels. Missing objects count as misses.

**+16 is primary.** For each training seed and recording we average over the six comparison saves. A lead requires a gain of at least three percentage points on both seeds in at least three common recordings. Reverse the rule for a deficit. “Unclear” means unresolved. It cannot establish equivalence. The two seed columns give +16 differences in percentage points, first model minus second. The fraction after each decision counts how many of the six paired checkpoint omissions keep that decision. +8 and +32 use the same rule. Two seeds give exploratory results.

Position and detection tables use percentages. We weight recordings and seeds equally. The first five horizon columns average the comparison saves and the last two use the endpoint alone. Checkpoint rows include the main +16 scores and any additional leads or deficits. Centre uses the alternate food reader. The secondary targets are poison on Discs and the paddle on Breakout. Missing columns give the share with no detection. Image RMSE uses the entire frame on grey levels from 0 to 255.

## Did masking help?

On seed 1, Shared gained 10.82 points on food and 4.52 on the ball at +16 over Mixed. Seed 2 gained just 0.57 and 0.40. No recording in either world cleared three points on both seeds. The disc centre reader gave the same decision. At +16 Shared missed fewer detections than Mixed in both worlds. At +32 the ball differences reversed sign across seeds, +4.69 and −3.47 points.

Against the two separate Mask models, Shared averaged about one point lower on food and 3.17 points lower on the ball at +16. At +32 the ball comparison changed from unresolved to a deficit when we left out the last paired checkpoint. That last save was especially variable for Mask, with 41.6% on seed 1 and 69.8% on seed 2. This was the only change among 108 omission checks.

| World | Model | +8 | +16 | +32 | +64 | +100 | Final +16 | Final +32 |
|---|---|---|---|---|---|---|---|---|
| Discs | Mixed | 66.94 | 25.72 | 3.59 | 0.55 | 0.44 | 28.15 | 3.88 |
| Discs | Shared | 72.60 | 31.42 | 5.06 | 0.79 | 0.58 | 34.45 | 5.81 |
| Discs | Mask | 73.84 | 32.42 | 5.10 | 0.72 | 0.56 | 34.99 | 5.98 |
| Breakout | Mixed | 90.01 | 80.67 | 52.72 | 19.88 | 8.65 | 83.96 | 58.71 |
| Breakout | Shared | 91.82 | 83.12 | 53.33 | 19.43 | 8.27 | 86.09 | 58.37 |
| Breakout | Mask | 93.21 | 86.29 | 56.22 | 20.45 | 8.68 | 86.83 | 55.68 |

![Scores for Mixed, Shared and Mask on each world by training seed.](images/scores.png)

### Paired comparisons

| Reader | Comparison | +16 seed 1 | +16 seed 2 | +16 | +8 | +32 |
|---|---|---|---|---|---|---|
| Food | Shared vs Mixed | +10.82 | +0.57 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Centre | Shared vs Mixed | +10.90 | +0.89 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Food | Shared vs Mask | -0.93 | -1.07 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Centre | Shared vs Mask | -0.81 | -0.94 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | Shared vs Mixed | +4.52 | +0.40 | unclear 6/6 | unclear 6/6 | unclear 6/6 |
| Ball | Shared vs Mask | -1.57 | -4.77 | unclear 6/6 | unclear 6/6 | unclear 5/6 |

### Checkpoint means (%)

| Reader | Model | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|
| Food +16 | Mixed | 22.53 | 24.07 | 26.37 | 25.46 | 27.73 | 28.15 |
| Food +16 | Shared | 29.30 | 30.54 | 30.54 | 32.25 | 31.42 | 34.45 |
| Food +16 | Mask | 31.08 | 31.03 | 31.86 | 33.28 | 32.28 | 34.99 |
| Ball +16 | Mixed | 76.88 | 76.38 | 82.23 | 80.25 | 84.31 | 83.96 |
| Ball +16 | Shared | 78.02 | 80.49 | 83.36 | 84.30 | 86.48 | 86.09 |
| Ball +16 | Mask | 84.16 | 84.90 | 85.84 | 88.51 | 87.52 | 86.83 |

### Detection and image error at +16

| World | Model | Food centre | Primary missing | Poison or paddle | Secondary missing | Image RMSE |
|---|---|---|---|---|---|---|
| Discs | Mixed | 25.44 | 5.81 | 41.97 | 3.46 | 22.98 |
| Discs | Shared | 31.34 | 3.34 | 48.62 | 2.02 | 21.99 |
| Discs | Mask | 32.21 | 2.86 | 50.59 | 1.83 | 21.56 |
| Breakout | Mixed | — | 9.25 | 96.44 | 1.17 | 7.62 |
| Breakout | Shared | — | 7.30 | 96.44 | 1.04 | 7.56 |
| Breakout | Mask | — | 6.54 | 96.58 | 1.06 | 7.38 |

## Cost and checks

Seed 1 used an RTX 3090 and seed 2 an RTX 4090. Each training seed used a dedicated card. Times come from the last training log entry and exclude evaluation.

| New run | Seed 1 minutes | Seed 2 minutes |
|---|---|---|
| Shared | 101.1 | 101.4 |

Starting weights matched. Shared and Mixed had identical hashes for every world’s input stream and replay draws within each seed. For the separate Mask runs we matched the configuration, initial weights, exposure and the logged error from copying the previous frame at each 1k interval. Those logs provide a weaker check than a full stream hash. An independent reading checked the training records, 288 score records, all 18 decisions and 108 paired omissions.

## Next

Keep Mixed as the simple shared baseline. A larger seed comparison could establish how often the large seed 1 gain repeats. The switch experiment (vm-00187) tests how much the model remembers when a world’s live stream ends.

## Reproduction

Use a fresh `OUT` and the project environments. Defaults expect the archived
vm-00170 runs and scores under `MIXED` and the vm-00180 Mask runs under
`DISCS` and `COURT`. Only the first 120k ticks of each Mask run enter this comparison.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00186"
make test
make -j2 train
make -j2 score
make tables
make check
make media
```

The original archive is `~/data/research/visual-motor-agent/exp_00186/`. The matched
movies are `videos/discs.mp4` and `videos/court.mp4`. Each shows a clean
history followed by 100 forecast frames from the endpoint models.

The [independent check](../dev/rehearsal_check.py) recounts the saved scores. The file `tables.md` includes checkpoint scores for the primary objects at +8, +16 and +32. The full breakdown by seed, offset and checkpoint is in `worlds.npz`. The file `decisions.json` holds recording differences and omission decisions. [The media script](../dev/rehearsal_media.py) makes the charts in `images/` and the movies in `videos/` under `OUT`. Each movie uses four fixed starts from recording 3001 with both training seeds shown together.
