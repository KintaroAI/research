# vm-00244 · How far apart can Discs visits be?

**Complete · 2026-12-21.** Source `exp/vm-00244` · [Plan](../tasks/00259-reminders.md) · [Training](../dev/recall_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/recall_scores.py) · [Audit](../dev/recall_check.py) · [Makefile](Makefile)

**Six 1,000-tick visits gave the highest minimum Discs accuracy before a visit.** With one such visit after every 40k letter ticks, the lowest pre-visit food score was 45.36%. With a single 6k visit after all 240k letter ticks it was 8.64%. This 36.72-point improvement came close to our protection criterion. No schedule met it. Once all practice was complete the single long visit had the highest food score, 49.41%.

[Explore the forecasts](/home/user/data/research/visual-motor-agent/exp_00244/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00244/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00244/summary.json)

![Fixed examples of letter shifts at +7 and moving Discs at +8](images/forecast.png)

## Comparison

We copied the [vm-00241](../00241-discs/README.md) 960k predictor and its 900,480-step AdamW state into all five schedules. Each alternated a block of A with a Discs visit lasting 2.5% as long. Every schedule received the same A grids and the same 6,000 new frames from the vm-00196 Discs recording in the same within-world order. Each trained on 240,000 A ticks and 6,000 Discs ticks for 230,748 updates on the RTX 4090. G240 repeats the uninterrupted gap on that same GPU as a control. The original vm-00241 ran on a 3090.

We tested immediately before **every** Discs visit. A protective schedule had to beat the G240 pre-visit food score by ten points at its worst visit, stay no more than ten points below the shared starting food score at those visits and keep A within five points of its starting score or higher at all checks. We prefer the longest gap that meets all three conditions. Here reminders use new observations. There is no replay from a memory buffer.

One six-layer Transformer saw 24 grayscale frames of 64 × 64 pixels and predicted the next eight jointly. [Shared vision](../00222-duration/README.md) stayed frozen. AdamW used a learning rate of 0.00003 and zero weight decay, with latent and pixel mean squared errors. Every 500 ticks we restarted the observation window. We used one update on each newest complete 32-frame window, giving 469 updates per episode. No replay, world labels or expert selection.

## Results

![Food accuracy by cumulative letter practice, with one dot before every Discs visit and the endpoint shown separately](images/visits.png)

| A gap | Visit length | Visits | Worst food % | Last pre-visit % | Final food % | Worst pre-visit A % | Lowest A % | Protective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 240,000 | 6,000 | 1 | 8.64 | 8.64 | 49.41 | 89.55 | 88.09 | No |
| 120,000 | 3,000 | 2 | 28.17 | 28.17 | 49.12 | 87.73 | 87.73 | No |
| 60,000 | 1,500 | 4 | 41.94 | 41.94 | 45.07 | 87.09 | 87.09 | No |
| 40,000 | 1,000 | 6 | 45.36 | 45.95 | 44.82 | 86.96 | 86.96 | No |
| 20,000 | 500 | 12 | 37.11 | 43.41 | 41.16 | 86.92 | 86.92 | No |

All five predictors started at 55.91% on food and 88.09% on A. They stayed above the 83.09% A threshold at every saved check. G40 came closest on food, with 929 hits out of 2,048 at its lowest pre-visit check, 0.55 percentage points below the 45.91% floor. Its last pre-visit reading was just above that floor, so judging only the final visit would reverse its classification. G240 on the 4090 closely repeated the previous 3090 control, which had scored 8.59% before the visit and 49.32% at the end.

**Frequency and duration changed together.** Twelve 500-tick visits gave a lower minimum than six 1,000-tick visits. Both minima occurred after 160k A ticks. At that point G20 had already seen 3,500 Discs ticks and G40 had seen 3,000. G40 had more food hits on each of the four open recordings. This is evidence for spacing as a way to keep more of the skill available during the interval. It does not establish an optimal interval or show that shorter visits were the cause.

## Reading the forecasts

All checks used frozen predictors on open recordings 1001, 3001, 3002 and 3003. The final exam stayed closed. For Discs, the [reader](../dev/cross_discs.py) looks for the true template within eight pixels per axis of the true position at +8. A hit is a positive match within two pixels. Undetected means no positive local match. Food and poison each have 2,048 targets, 512 per recording. The hits column counts food. Copying the last frame gets 1.07% of food centers right.

A shifts all 16 letters one cell to the right around a single ring in reading order every seven ticks. At +7 every cell has changed once. We score 128 held-out grids at seven ages, or 14,336 letters across 896 pages. A clear hit is correct with pixel RMSE within 20% of ink-to-paper contrast. A pages counts fully correct pages. Display ages on one grid are correlated. Elapsed ticks count from the start of this experiment.

Pre-visit rows give the A and Discs ticks already seen since the fork. A last pre-visit score follows a different amount of Discs practice in each schedule. Only the final rows match total exposure exactly. More frequent visits also give more chances to observe a low pre-visit score.

| Arm | Check | A ticks | Discs ticks | Elapsed | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G240 | Start | 0 | 0 | 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| G240 | Pre 1 | 240,000 | 0 | 240,000 | 8.64 | 177 | 448 | 21.88 | 212 | 89.55 | 87.10 | 765 |
| G240 | End | 240,000 | 6,000 | 246,000 | 49.41 | 1012 | 25 | 56.59 | 62 | 89.36 | 84.86 | 713 |
| G120 | Start | 0 | 0 | 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| G120 | Pre 1 | 120,000 | 0 | 120,000 | 41.85 | 857 | 49 | 49.90 | 52 | 87.73 | 86.33 | 757 |
| G120 | Pre 2 | 240,000 | 3,000 | 243,000 | 28.17 | 577 | 77 | 40.09 | 92 | 89.50 | 87.15 | 765 |
| G120 | End | 240,000 | 6,000 | 246,000 | 49.12 | 1006 | 30 | 54.49 | 67 | 89.68 | 86.61 | 745 |
| G60 | Start | 0 | 0 | 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| G60 | Pre 1 | 60,000 | 0 | 60,000 | 50.93 | 1043 | 19 | 59.38 | 19 | 87.09 | 86.21 | 761 |
| G60 | Pre 2 | 120,000 | 1,500 | 121,500 | 52.39 | 1073 | 53 | 57.13 | 47 | 87.68 | 86.26 | 756 |
| G60 | Pre 3 | 180,000 | 3,000 | 183,000 | 44.92 | 920 | 28 | 53.47 | 57 | 89.18 | 87.04 | 764 |
| G60 | Pre 4 | 240,000 | 4,500 | 244,500 | 41.94 | 859 | 52 | 46.78 | 110 | 89.40 | 87.15 | 764 |
| G60 | End | 240,000 | 6,000 | 246,000 | 45.07 | 923 | 46 | 52.25 | 76 | 89.73 | 87.12 | 758 |
| G40 | Start | 0 | 0 | 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| G40 | Pre 1 | 40,000 | 0 | 40,000 | 55.03 | 1127 | 17 | 63.13 | 18 | 87.42 | 86.24 | 762 |
| G40 | Pre 2 | 80,000 | 1,000 | 81,000 | 49.95 | 1023 | 38 | 57.96 | 46 | 86.96 | 86.10 | 768 |
| G40 | Pre 3 | 120,000 | 2,000 | 122,000 | 51.46 | 1054 | 55 | 56.84 | 67 | 87.73 | 86.32 | 757 |
| G40 | Pre 4 | 160,000 | 3,000 | 163,000 | 45.36 | 929 | 25 | 53.81 | 49 | 88.74 | 86.98 | 765 |
| G40 | Pre 5 | 200,000 | 4,000 | 204,000 | 45.41 | 930 | 31 | 52.64 | 46 | 89.00 | 86.97 | 768 |
| G40 | Pre 6 | 240,000 | 5,000 | 245,000 | 45.95 | 941 | 47 | 50.05 | 97 | 89.51 | 87.21 | 764 |
| G40 | End | 240,000 | 6,000 | 246,000 | 44.82 | 918 | 43 | 51.86 | 66 | 89.68 | 87.10 | 758 |
| G20 | Start | 0 | 0 | 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| G20 | Pre 1 | 20,000 | 0 | 20,000 | 55.96 | 1146 | 12 | 63.72 | 15 | 87.13 | 86.00 | 763 |
| G20 | Pre 2 | 40,000 | 500 | 40,500 | 50.39 | 1032 | 20 | 54.98 | 28 | 87.38 | 86.23 | 761 |
| G20 | Pre 3 | 60,000 | 1,000 | 61,000 | 49.71 | 1018 | 25 | 55.71 | 38 | 87.07 | 86.12 | 756 |
| G20 | Pre 4 | 80,000 | 1,500 | 81,500 | 50.34 | 1031 | 52 | 56.01 | 44 | 86.92 | 86.09 | 768 |
| G20 | Pre 5 | 100,000 | 2,000 | 102,000 | 47.31 | 969 | 48 | 58.54 | 82 | 87.37 | 86.24 | 763 |
| G20 | Pre 6 | 120,000 | 2,500 | 122,500 | 45.31 | 928 | 31 | 57.62 | 41 | 87.67 | 86.33 | 758 |
| G20 | Pre 7 | 140,000 | 3,000 | 143,000 | 40.43 | 828 | 17 | 52.54 | 35 | 87.83 | 86.48 | 766 |
| G20 | Pre 8 | 160,000 | 3,500 | 163,500 | 37.11 | 760 | 53 | 46.14 | 41 | 88.20 | 86.61 | 767 |
| G20 | Pre 9 | 180,000 | 4,000 | 184,000 | 42.14 | 863 | 28 | 52.98 | 40 | 88.44 | 86.50 | 763 |
| G20 | Pre 10 | 200,000 | 4,500 | 204,500 | 41.55 | 851 | 41 | 48.63 | 93 | 88.78 | 86.85 | 768 |
| G20 | Pre 11 | 220,000 | 5,000 | 225,000 | 44.09 | 903 | 49 | 48.97 | 103 | 89.45 | 87.30 | 764 |
| G20 | Pre 12 | 240,000 | 5,500 | 245,500 | 43.41 | 889 | 33 | 50.44 | 93 | 89.34 | 87.16 | 765 |
| G20 | End | 240,000 | 6,000 | 246,000 | 41.16 | 843 | 53 | 48.44 | 77 | 89.39 | 87.01 | 761 |

**Sensitivity to the test recordings.** We also removed one open recording at a time from the saved food counts. At every checkpoint we summed hits on the remaining three recordings and divided by 1,536 targets. G40 still had the best pre-visit minimum in all four comparisons. Its drop from its corresponding starting score to its minimum was 11.72, 10.94, 9.96 or 10.09 points when omitting 1001, 3001, 3002 or 3003, respectively. That puts one comparison on the other side of the ten-point boundary. This exploratory check shows why the narrow miss needs confirmation. The planned decision uses all four recordings.

The final check follows a different length of uninterrupted Discs practice in each schedule. G240 had just watched 6k ticks of Discs, while G40 had just watched 1k. G40 finished at 44.82%, down from 45.95% before its last visit. More frequent practice did not guarantee a higher endpoint. The G240 and G120 endpoints differed by only six food hits.

## Reproduction

Run in the experiment directory with the project’s CPU and GPU Python environments. Keep the archived inputs under the Makefile’s data path and use a fresh output folder. This uses the frozen vision from vm-00222, the vm-00196 Discs tape and the vm-00241 parent checkpoint.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/reminder_plot.py --out "$OUT"
```

The independent CPU audit reconstructs training inputs and checkpoint clocks, checks parent weights and optimizer state, samples predictions and recounts the open forecasts. This is a one-seed exploratory comparison.

A clean export of `exp/vm-00244` matched the recorded source and configuration hashes and passed all 125 tests. We used the saved training checkpoints and traces for the five schedules. Replaying all forecasts from that code matched the original pixels exactly. The independent audit passed and the summary, figures, video and interactive gallery were reproduced byte for byte.

## Next

Hold the six 1,000-tick visits and their timing fixed. Compare these fresh Discs windows with six visits drawn from the predictor’s pre-gap experience. Keep the letter stream and total update count the same. This would test whether stored experience can provide a similar benefit during a real absence.
