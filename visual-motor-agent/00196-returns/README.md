# vm-00196 · How often should a model revisit each world?

**Complete · 2026-12-18.** Source `exp/vm-00196` · [Task 00210](../tasks/00210-returns.md) · [Makefile](Makefile) · [Trainer](../dev/returns_train.py) · [Evaluation](../dev/returns_eval.py)

**A single averaged model kept both skills with 250-tick visits.** Across the cycles ending at 160k, 200k and 240k ticks, the 4,000-update average located 90.59% of balls after training on Discs and 37.33% of food targets after Breakout. Both were within 0.2 percentage points of the scores immediately after training on the target world. With 2,000-tick visits the same average retained 54.21% of balls and 19.97% of food targets.

**Longer training also worked.** With 2,000-tick visits and a 7,000-update average, retention reached 93.18% on balls and 41.41% on food in the last three sampled cycles of a million ticks. Feeding a slow average back into learning with fast decay gave no consistent retention gain at 240k. That intervention was tested at only one pair of rates.

## Visit length at equal training time

All entries are percentages of targets within two pixels at +16 after visiting the other world. Each row uses two training seeds, three early cycles and four open recordings per world. Live is the current trainable model. H4000 is a separate exponential moving average of that same model with a 4,000-update half-life. Each evaluated predictor runs alone with all its parameters shared between worlds.

| Ticks per visit | Live ball | Live food | H4000 ball | H4000 food |
|---:|---:|---:|---:|---:|
| 100 | 33.12 | 12.54 | 44.72 | 18.99 |
| 250 | 66.85 | 24.73 | 90.59 | 37.33 |
| 500 | 32.21 | 21.68 | 87.29 | 35.25 |
| 1,000 | 5.22 | 21.02 | 81.76 | 35.33 |
| 2,000 | 0.08 | 7.83 | 54.21 | 19.97 |

Switching every 250, 500 or 1,000 ticks improved both retention measures against 2,000 ticks at every matching view, including Live. The 1,000-tick Live lead on retained balls became unresolved without the final cycle. With 100-tick visits one of the two runs produced the same encoder output for all 512 tested histories at 240k. Its scores are included.

I would use **250 ticks with H4000** for the next short-run reference. This is a descriptive choice. The comparisons were against 2,000 ticks, with no planned test ranking 250 against 500 or selecting a single best rate. The strongest practical result at 250 ticks was how little the choice of averaging rate mattered. Even H1000 retained 89.73% of balls and 35.72% of food. For context, [vm-00193](../00193-cadence/README.md) alternated every tick and scored 89.06% and 31.96% at H1000 on these measures.

![Both recent and retained skills by world, switching interval and averaging rate](images/returns.png)

## Longer training

**The gain persisted across both seeds and all three late cycles.** On the 2,000-tick schedule, H7000 retained 93.18% ball accuracy after Discs, up from 58.78% in the early window. It retained 41.41% food accuracy after Breakout, up from 18.83%. The recent-world scores also rose. Each of the four leads survived leaving out any paired cycle. Longer training helped every view on all four measures, even Live. Here, H is the half-life of the weight average in optimizer updates.

Live had substantial trouble when the world changed. Its late ball accuracy after Discs averaged 63.26% on seed 1 and 18.55% on seed 2. The H7000 average narrowed that gap to 93.99% and 92.37%. The model predicting each world used the exact same weights for both forecasts at any one checkpoint. There was no model selector.

![Ball and food retention by seed over eight cycles of the million-tick runs](images/trajectory.png)

**The cost of a longer half-life changed with training.** Across the three early cycles H7000 averaged 71.07% on recent balls versus 77.24% for Live. This deficit became unresolved without the first cycle. H2000, H3000 and H4000 all improved both retention measures without a detected deficit in the three-cycle comparison. By the late window every tested average passed the retention rule against Live. H3000 and H4000 each retained more food than H1000. Neither could be distinguished from H7000 late on any of the four comparisons. The small number of seeds leaves the ranking among those three open.

## Feedback from the slow weights

Feedback lets the slow copy affect the very next prediction and update. Let W be the trainable vector, S the slow vector and U the provisional AdamW result computed at W. We performed these operations in order.

```text
S_next = S + (1 − 2^(−1/3000)) × (U − S)
W_next = S_next + 2^(−1/7000) × (U − S_next)
```

Both use float64 for the transfer arithmetic, with W stored in float32 before the next gradient. The residual W − S represents fast changes. With zero optimizer displacement, transfer and extra decay together halve the residual every 2,100 updates before rounding. In that idealized case about 70% of an isolated step ultimately settles into S. The transfer rate is fixed. Prediction error can affect the optimizer displacement but does not directly gate transfer.

**The feedback test did not pass.** Across the three early cycles, Live retained 0.18% of balls versus 0.08% for ordinary training. Food retention rose from 7.83% to 15.22% in the mean. The individual effects were −0.24 and +15.02 percentage points. No Live difference cleared the paired rule, even when leaving out a cycle. The slow copy retained 46.32% of balls and 26.87% of food compared with 48.80% and 19.55% for passive H3000. These differences were unresolved over three cycles. At 240k alone and when omitting the first cycle, slow ball retention was worse with feedback. This comparison covers one transfer and decay setting at 240k. We have no long-run feedback result.

## Familiarity and fast memory

[Task 00212](../tasks/00212-familiarity.md) was added after some passive scores were available and before the first Feedback run. It asks whether known input causes less change in slow memory. It did not change training or the main decisions.

At the twelve stored Feedback phases the root mean square (RMS) size of W − S was 5.17% to 8.01% of the RMS size of S. It was still appreciable at the end of each visit. The RMS distance moved by S over one captured 2,000-tick block was 0.00320–0.00331 for the three Discs blocks on seed 1 and 0.00291–0.00296 for the three Breakout blocks on seed 2. These measurements use the rounded weights available at those checkpoints.

We made disposable CPU copies of both terminal Feedback states, including the original float64 S, AdamW moments and optimizer clocks. Each copy received 64 updates of eight 32-frame windows from one 2,000-frame segment. For every combination of seed and world we paired four previously seen segments with four future ones across the 120,000-frame training boundary. The same relative window offsets were used in each pair. We checked forecasts on 16 windows drawn from separate frames at the end of each segment. Of 8,192 future windows used for updates, 19 in one Breakout segment were identical to earlier training clips. None of the 256 future windows used to measure prediction error repeated an earlier clip.

The probes use ordinary CPU AdamW, with all draws from the test segment. We measured root mean square error on eight forecast frames, in grey levels. The exposure comparison uses the initial slow-only forecast error. To isolate how much the updates changed slow weights, we computed a second trajectory with the same transfer and decay but zero optimizer displacement. Extra movement is the RMS of the difference between the two slow vectors after 64 steps. It includes inherited optimizer momentum. The rule required at least a 10% increase in both quantities for future segments in each group.

| World | Seed | Visit | Initial slow error, seen | Future | Extra slow movement, seen | Future | Movement ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| Breakout | 1 | Switch | 5.71 | 5.86 | 2.320e−5 | 2.347e−5 | 1.012 |
| Breakout | 2 | Stay | 5.00 | 4.91 | 1.402e−5 | 1.430e−5 | 1.020 |
| Discs | 1 | Stay | 11.76 | 12.53 | 1.700e−5 | 1.896e−5 | 1.115 |
| Discs | 2 | Switch | 12.03 | 12.51 | 3.450e−5 | 3.537e−5 | 1.025 |

**None of the four groups or 16 individual pairs met both thresholds.** Future segments mostly produced only small changes in slow error. This gives limited evidence about genuinely unfamiliar inputs. The two worlds were already familiar and this check does not isolate high prediction error as a cause.

**Switching back to a familiar world had a larger effect.** Slow-only prediction started more accurate than Live on all 16 switch probes. Live error fell from 13.22 to 11.78 after one update, 9.59 after eight and 8.74 after 64, while slow error changed from 9.03 to 8.99. When staying in the most recent world, Live changed from 8.66 to 8.65. Extra slow movement was about 1.81 times as large on switches, averaged across seen and future segments. This is descriptive because the starting order, seed and world of each switch are linked.

## Why the 100-tick mean is misleading

One run lost the ability to distinguish inputs. The other learned both skills. With H1000 the first seed retained 88.78% of balls and 37.32% of food over the three cycles. Seed 2 scored zero on both at every phase, across Live and all five averages. Neither changing the reader for food nor looking at +8 restored the missing detections.

The [encoder check](../dev/returns_codes.py) was added after seeing those zeros. We replayed the 240k Live model on the 256 regular starts of recording 1001 in each world and matched every stored squared pixel error at +8, +16 and +32. Both seeds saw 512 distinct 24-frame histories. Each produced 512 distinct vectors just before the encoder's final tanh. On seed 1, those became 512 distinct codes and 512 distinct forecasts at +16. On seed 2 every one of the 3,145,728 code values rounded to +1 or −1 in float32, with identical signs across all histories. The smallest absolute input to tanh was 9.63. The transformer received a single representation for both worlds, and the model produced a single +16 image. The update log and input checks passed. This locates the failure in the encoder at that checkpoint. It does not tell us why training reached saturation.

## What was trained

We trained the [Eight model](../dev/latent_wm.py) from scratch with 4,113,348 parameters. The encoder turns 24 observed frames into six grids of codes, and the transformer predicts two new grids in one pass. The decoder paints eight frames. Forecasts feed predicted codes back in blocks of eight through +32. No world label, reward input or model selection was used. The agent watches a scripted Breakout game and moving discs without acting.

The [schedules](../dev/returns_plan.py) share a continuous 500,000-frame tape of each world per seed. Short runs use the first 120,000 frames per world. A paused world resumes at its next frame. Training uses the newest complete 32-frame window plus seven replay windows sampled with replacement from that world's observed prefix. After 31 warm-up observations per world there is one optimizer step per tick. The joint reconstruction, code and pixel objective, AdamW at 0.0003 with zero weight decay, deterministic CUDA graphs and 64-bit averaging follow [vm-00193](../00193-cadence/README.md). The five passive averages begin at the model initialization. Every step moves each average a fraction `1 − 2^(−1/H)` toward the updated weights. Only Feedback changes what the optimizer sees next.

**Return** uses 2,000-tick visits for 1M ticks. **B100, B250, B500 and B1000** use the stated visit lengths for 240k ticks. **Feedback** uses 2,000-tick visits for 240k. Each condition uses two seeds. Seed 1 begins with Breakout and seed 2 with Discs. The starting world and initialization therefore change together. The first checkpoint in each pair has one fewer block of the other world. Only the second checkpoint has equal exposure. Differences across visit lengths include these timing effects.

### Evaluation and decisions

Each model starts from 64 real observations and forecasts without learning. Evaluation uses 256 starts in each of recordings 1001 and 3001–3003 in each world. The final recording 2001 remains closed. A hit places a fully visible active ball or food centre within two pixels at +16. A missing detection is a miss. We weight recordings and cycles equally. The early window uses cycle ends 160k, 200k and 240k. The late window uses 920k, 960k and 1M. The 480k and 720k pairs show the trajectory only.

A lead requires at least three percentage points on both seeds in three or more common recordings after averaging three matched cycles. A deficit uses the reverse rule. Other differences are unresolved, which does not establish equivalence. Retention requires a lead on at least one skill after the other world with no detected deficit on either skill at either phase. The long-run test specifically required a lead for H7000 on balls after Discs with no deficit. The feedback test required retention for Live relative to early Return Live.

The comparisons are exploratory. Each pair shares training data, phases and exam starts. The number of independent training seeds is two. Full results including all horizons, missing detections, alternate food readings, end-only decisions and each leave-one-cycle-out verdict are in `tables.md` and `decisions.json` in the archive.

## Paired scores

The following tables report percentages averaged over the four open recordings. The full set of switching and feedback scores appears in the chart above.

### Recent and previous skills in the 2,000-tick schedule

| Window | Weights | Ball after Breakout | Ball after Discs | Food after Discs | Food after Breakout |
| --- | --- | ---: | ---: | ---: | ---: |
| Early | Live | 77.24 | 0.08 | 21.29 | 7.83 |
| Early | H1000 | 84.02 | 16.32 | 25.77 | 14.10 |
| Early | H2000 | 79.90 | 38.91 | 24.69 | 17.95 |
| Early | H3000 | 77.23 | 48.80 | 23.92 | 19.55 |
| Early | H4000 | 75.69 | 54.21 | 23.09 | 19.97 |
| Early | H7000 | 71.07 | 58.78 | 20.31 | 18.83 |
| Late | Live | 91.88 | 40.91 | 36.97 | 25.22 |
| Late | H1000 | 93.31 | 86.66 | 42.97 | 32.78 |
| Late | H2000 | 93.22 | 91.52 | 42.34 | 37.16 |
| Late | H3000 | 93.28 | 92.44 | 42.10 | 38.31 |
| Late | H4000 | 93.30 | 92.89 | 42.31 | 39.43 |
| Late | H7000 | 93.35 | 93.18 | 42.47 | 41.41 |

### Earlier and later predictions

For B250 H4000, retained food accuracy falls from 37.33% at +16 to 6.65% at +32. Retaining a learned skill across world switches still leaves a substantial long-horizon forecasting problem.

Retention after the opposite world. Missing is the percentage of eligible targets with no detection at +16. Food centre uses the alternate reader at +16. Each row averages over seeds and the three cycles of the indicated window.

| Arm | Weights | Ball +8 | +16 | +32 | Missing ball | Food +8 | +16 | +32 | Missing food | Food centre |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B100 | Live | 42.15 | 33.12 | 17.05 | 54.54 | 32.76 | 12.54 | 1.81 | 52.01 | 12.28 |
| B250 | Live | 79.29 | 66.85 | 35.82 | 15.03 | 65.93 | 24.73 | 4.10 | 4.08 | 24.61 |
| B250 | H4000 | 94.52 | 90.59 | 73.85 | 5.55 | 77.37 | 37.33 | 6.65 | 2.33 | 36.98 |
| B500 | H4000 | 91.93 | 87.29 | 66.29 | 6.70 | 76.27 | 35.25 | 6.06 | 2.97 | 35.12 |
| B1000 | H4000 | 85.75 | 81.76 | 58.39 | 11.85 | 75.90 | 35.33 | 5.92 | 3.45 | 35.13 |
| Return early | Live | 0.65 | 0.08 | 0.02 | 99.82 | 32.28 | 7.83 | 0.87 | 46.91 | 7.62 |
| Return early | H3000 | 56.10 | 48.80 | 27.74 | 40.91 | 59.59 | 19.55 | 2.35 | 10.14 | 19.24 |
| Feedback | Live | 1.61 | 0.18 | 0.00 | 99.50 | 51.90 | 15.22 | 1.86 | 17.11 | 14.95 |
| Feedback | H3000 | 59.22 | 46.32 | 24.33 | 46.48 | 69.04 | 26.87 | 4.17 | 5.37 | 26.62 |
| Return late | Live | 36.07 | 40.91 | 31.58 | 51.44 | 66.78 | 25.22 | 3.80 | 9.36 | 25.11 |
| Return late | H7000 | 94.96 | 93.18 | 82.49 | 5.27 | 81.41 | 41.41 | 7.99 | 3.20 | 41.39 |

<details>
<summary>Retention at +16 by seed and cycle</summary>

Each cell gives accuracy in percent on the other world. The first three scores are for ball tracking after Discs. The last three are for food after Breakout.

| Arm | Weights | Seed | Ball 160k | Ball 200k | Ball 240k | Food 160k | Food 200k | Food 240k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B100 | Live | 1 | 61.97 | 72.17 | 64.55 | 23.49 | 24.07 | 27.69 |
| B100 | Live | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B100 | H1000 | 1 | 85.94 | 90.10 | 90.29 | 35.64 | 37.40 | 38.92 |
| B100 | H1000 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B100 | H2000 | 1 | 86.43 | 90.30 | 90.89 | 36.13 | 38.28 | 39.11 |
| B100 | H2000 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B100 | H3000 | 1 | 86.43 | 90.10 | 91.48 | 36.08 | 38.62 | 38.92 |
| B100 | H3000 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B100 | H4000 | 1 | 86.73 | 90.00 | 91.58 | 36.28 | 38.57 | 39.11 |
| B100 | H4000 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B100 | H7000 | 1 | 86.53 | 89.11 | 91.48 | 36.23 | 38.53 | 40.28 |
| B100 | H7000 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B250 | Live | 1 | 70.10 | 66.93 | 75.35 | 22.02 | 25.73 | 30.52 |
| B250 | Live | 2 | 60.79 | 72.67 | 55.25 | 21.24 | 22.02 | 26.86 |
| B250 | H1000 | 1 | 88.31 | 91.29 | 91.58 | 31.93 | 35.99 | 38.13 |
| B250 | H1000 | 2 | 88.22 | 88.41 | 90.59 | 33.40 | 36.87 | 37.99 |
| B250 | H2000 | 1 | 90.00 | 91.38 | 92.57 | 33.50 | 37.79 | 38.72 |
| B250 | H2000 | 2 | 88.91 | 89.70 | 90.89 | 34.08 | 37.21 | 39.31 |
| B250 | H3000 | 1 | 90.00 | 91.48 | 92.28 | 34.08 | 38.33 | 39.21 |
| B250 | H3000 | 2 | 88.91 | 89.60 | 90.99 | 34.28 | 37.65 | 39.79 |
| B250 | H4000 | 1 | 90.29 | 91.88 | 92.28 | 34.38 | 37.84 | 40.14 |
| B250 | H4000 | 2 | 89.11 | 88.91 | 91.09 | 33.98 | 37.94 | 39.70 |
| B250 | H7000 | 1 | 89.90 | 91.98 | 92.28 | 34.67 | 37.60 | 40.09 |
| B250 | H7000 | 2 | 88.81 | 89.80 | 90.39 | 33.50 | 36.23 | 39.45 |
| B500 | Live | 1 | 31.78 | 49.90 | 47.63 | 18.60 | 21.92 | 25.15 |
| B500 | Live | 2 | 2.08 | 24.56 | 37.33 | 18.07 | 23.14 | 23.19 |
| B500 | H1000 | 1 | 81.88 | 85.94 | 88.51 | 33.50 | 34.18 | 35.55 |
| B500 | H1000 | 2 | 79.51 | 83.56 | 86.24 | 29.59 | 33.06 | 34.33 |
| B500 | H2000 | 1 | 84.95 | 87.32 | 89.90 | 34.13 | 35.35 | 36.96 |
| B500 | H2000 | 2 | 81.98 | 86.14 | 88.02 | 30.57 | 34.23 | 35.55 |
| B500 | H3000 | 1 | 85.44 | 88.02 | 90.30 | 34.77 | 36.47 | 37.60 |
| B500 | H3000 | 2 | 81.98 | 86.24 | 88.61 | 30.96 | 34.13 | 35.94 |
| B500 | H4000 | 1 | 85.84 | 89.21 | 89.60 | 35.11 | 36.82 | 37.16 |
| B500 | H4000 | 2 | 82.87 | 87.03 | 89.21 | 31.93 | 34.23 | 36.28 |
| B500 | H7000 | 1 | 86.04 | 88.12 | 89.31 | 34.72 | 36.38 | 38.09 |
| B500 | H7000 | 2 | 82.87 | 87.42 | 89.80 | 32.28 | 35.01 | 36.23 |
| B1000 | Live | 1 | 0.00 | 0.00 | 11.49 | 22.22 | 24.07 | 22.71 |
| B1000 | Live | 2 | 4.16 | 9.70 | 5.94 | 14.40 | 20.31 | 22.41 |
| B1000 | H1000 | 1 | 34.95 | 56.04 | 73.56 | 31.20 | 33.94 | 33.69 |
| B1000 | H1000 | 2 | 70.80 | 77.43 | 81.78 | 25.29 | 31.88 | 33.74 |
| B1000 | H2000 | 1 | 59.11 | 74.65 | 84.16 | 33.45 | 35.25 | 36.57 |
| B1000 | H2000 | 2 | 79.01 | 83.07 | 86.04 | 29.79 | 34.03 | 36.18 |
| B1000 | H3000 | 1 | 64.35 | 80.89 | 86.63 | 34.67 | 35.45 | 38.09 |
| B1000 | H3000 | 2 | 80.69 | 84.55 | 87.03 | 31.49 | 35.01 | 36.52 |
| B1000 | H4000 | 1 | 66.83 | 82.48 | 86.93 | 34.67 | 35.69 | 39.06 |
| B1000 | H4000 | 2 | 81.19 | 85.74 | 87.42 | 31.64 | 34.57 | 36.33 |
| B1000 | H7000 | 1 | 66.43 | 83.37 | 87.72 | 32.28 | 35.55 | 38.87 |
| B1000 | H7000 | 2 | 81.88 | 85.94 | 87.92 | 32.08 | 34.52 | 36.18 |
| Return | Live | 1 | 0.00 | 0.00 | 0.50 | 8.64 | 14.40 | 15.38 |
| Return | Live | 2 | 0.00 | 0.00 | 0.00 | 0.29 | 3.22 | 5.03 |
| Return | H1000 | 1 | 2.67 | 20.20 | 42.58 | 12.74 | 20.02 | 21.00 |
| Return | H1000 | 2 | 0.00 | 3.17 | 29.31 | 4.83 | 12.01 | 13.96 |
| Return | H2000 | 1 | 25.74 | 50.89 | 69.70 | 15.77 | 22.66 | 23.34 |
| Return | H2000 | 2 | 2.18 | 26.63 | 58.32 | 9.38 | 17.38 | 19.19 |
| Return | H3000 | 1 | 36.63 | 62.87 | 77.72 | 17.14 | 23.93 | 25.44 |
| Return | H3000 | 2 | 7.33 | 42.08 | 66.14 | 11.18 | 18.21 | 21.39 |
| Return | H4000 | 1 | 41.48 | 67.92 | 80.30 | 17.82 | 23.68 | 26.03 |
| Return | H4000 | 2 | 14.26 | 50.59 | 70.69 | 12.45 | 17.72 | 22.12 |
| Return | H7000 | 1 | 43.86 | 72.08 | 81.49 | 18.07 | 23.14 | 26.51 |
| Return | H7000 | 2 | 22.97 | 59.80 | 72.47 | 10.60 | 14.89 | 19.78 |
| Feedback | Live | 1 | 0.10 | 0.10 | 0.79 | 10.84 | 13.77 | 13.09 |
| Feedback | Live | 2 | 0.00 | 0.00 | 0.10 | 15.58 | 17.68 | 20.36 |
| Feedback | H3000 | 1 | 37.43 | 59.21 | 72.28 | 20.17 | 23.05 | 25.29 |
| Feedback | H3000 | 2 | 14.55 | 34.95 | 59.51 | 29.88 | 28.81 | 34.03 |

| Arm | Weights | Seed | Ball 920k | Ball 960k | Ball 1M | Food 920k | Food 960k | Food 1M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Return | Live | 1 | 49.11 | 61.28 | 79.40 | 28.61 | 33.40 | 29.00 |
| Return | Live | 2 | 14.66 | 4.65 | 36.33 | 19.92 | 16.85 | 23.54 |
| Return | H1000 | 1 | 91.38 | 91.58 | 92.18 | 36.04 | 38.13 | 36.08 |
| Return | H1000 | 2 | 79.50 | 78.91 | 86.43 | 29.64 | 25.98 | 30.81 |
| Return | H2000 | 1 | 92.57 | 93.76 | 93.17 | 40.04 | 41.75 | 40.62 |
| Return | H2000 | 2 | 89.01 | 89.70 | 90.89 | 33.94 | 32.03 | 34.57 |
| Return | H3000 | 1 | 93.66 | 94.16 | 93.66 | 40.77 | 43.07 | 42.19 |
| Return | H3000 | 2 | 90.39 | 91.19 | 91.58 | 34.96 | 33.50 | 35.35 |
| Return | H4000 | 1 | 93.76 | 94.25 | 93.76 | 42.19 | 44.68 | 43.41 |
| Return | H4000 | 2 | 91.48 | 91.98 | 92.08 | 35.89 | 34.38 | 36.04 |
| Return | H7000 | 1 | 93.96 | 94.35 | 93.66 | 43.75 | 45.61 | 45.46 |
| Return | H7000 | 2 | 92.27 | 92.57 | 92.27 | 37.26 | 37.50 | 38.87 |

</details>

## Verification

All twelve runs completed on one RTX 3090 with PyTorch 2.14.1+cu130. There were 4,400,000 ticks and 4,399,256 valid optimizer updates. [The training audit](../dev/returns_check.py) checked the saved stream hashes, update order, optimizer states and 504 forecast checkpoints. Both seeds' Live, H1000 and H7000 weights on the first six Return phases reproduced all 36 corresponding [vm-00193](../00193-cadence/README.md) snapshots exactly. A GPU parity test compared the Feedback arithmetic with direct steps through 105 updates.

[An independent recount](../dev/returns_recount.py) checked all 4,032 per-recording results, 74 comparison pairs, 1,332 verdicts and endpoints, and 3,996 cycle omissions. [The charts and movie](../dev/returns_media.py) use the same archive. The 48-second video shows the first four starts of work recording 1001 in both worlds. It illustrates Return Live and H7000 early and late, B100 Live and Feedback Live. Only training seed 1 is shown. It does not show the collapsed seed or the 250-tick schedule.

## Next

Use 250 ticks and H4000 as a short-run reference. Test the [fixed learning masks](../tasks/00211-fixed-mask.md) at 2,000 ticks, where there is room to improve both retention measures. The masks have only been planned. Testing the apparent saturation failure would require separating starting order from initialization. To test consolidation in response to genuinely unfamiliar dynamics, start from the same model and compare a controlled rule change with ordinary continuation.

## Reproduction

Run in this directory with a fresh local output directory. The input checks use the vm-00193 tape metadata and early Short checkpoints, plus the vm-00170 open recording fingerprints for scoring. Use the CPU and CUDA Python environments described in [the topic guide](../CLAUDE.md). Change the Makefile variables `PREVIOUS`, `MIXED`, `PYTHON` and `TORCH` for other paths.

```sh
export OUT=$(mktemp -d /tmp/vm196.XXXXXXXX)
make test
make -j4 tapes
make check-tapes
make CARD=0 parity
make CARD=0 train
make -j6 THREADS=4 score
make THREADS=4 tables check media
```

The training queue uses one GPU at a time. CPU scoring can follow the published checkpoints with `FOLLOW=1` during training. Run the checks and media after all training and scoring processes have finished. The final recording 2001 stays closed.

### Familiarity supplement

[Task 00212](../tasks/00212-familiarity.md) was planned before the first Feedback run, after some passive scores were available. It measures residuals at the stored checkpoints and applies 64 diagnostic updates to disposable CPU copies with the original optimizer moments. It leaves the lives and their comparisons unchanged.

```sh
make -f ../dev/returns_familiarity.mk -j2 THREADS=4 probes
make -f ../dev/returns_familiarity.mk summarize
```

The default destination is `$OUT/familiarity`. Set `SUPPLEMENT` to use another parent directory.

### Post-hoc encoder check

Use four CPU threads, as in production scoring. In a five-thread replay one rounded pixel-error sum differed by one unit on the first recording checked. The four-thread replay matches the archive exactly.

```sh
(cd ../dev && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ./venv/bin/python -B returns_codes.py --out "$OUT")
```

The default archive is `~/data/research/visual-motor-agent/exp_00196/`. It contains the input tapes, checkpoints, optimizer states, raw scores, generated tables, familiarity records, source snapshots, integrity manifests and `videos/returns.mp4`.
