# vm-00243 · Do letter shifts survive a long stretch of Discs?

**Complete · 2026-12-21.** Source `exp/vm-00243` · [Plan](../tasks/00258-reverse-gap.md) · [Training](../dev/recall_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/recall_scores.py) · [Audit](../dev/recall_check.py) · [Makefile](Makefile)

**Discs practice also displaced the letter skill.** After 240k ticks watching only moving Discs, exact letter accuracy seven frames ahead fell from 88.09% to 2.75%. The predictor still located 59.23% of food centers within two pixels at +8. From 96k onward it produced zero fully correct pages out of 896 at each check.

[Explore the forecasts](/home/user/data/research/visual-motor-agent/exp_00243/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00243/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00243/summary.json)

![Fixed examples of letter shifts at +7 and moving Discs at +8](images/forecast.png)

## Comparison

We started at the [vm-00241](../00241-discs/README.md) 960,000-tick checkpoint, after 480k ticks of A and 480k of moving Discs. We kept the 900,480-step optimizer state. Both tasks had cleared their acquisition thresholds immediately after A and after Discs. Across those two checks A scored 87.70% and 88.09%, and food scored 54.39% and 55.91%.

This time we trained only on Discs for 240,000 ticks, giving 480 episodes and 225,120 new updates on the RTX 3090. The [recording generator](../dev/cadence_tape.py) reproduced the original 500k frames of vm-00196 seed 1 exactly and continued to 720k frames. We used frames 480,000 through 719,999 in chronological order. No earlier training frames were repeated. There was no A practice after the fork.

The primary comparison is the decline in A from the fork after 48k and 240k Discs ticks. Ten percentage points counts as substantial. A below 16.25% counts as loss. Food must stay at or above 11.07421875% to count as acquired throughout.

One six-layer Transformer saw 24 grayscale frames of 64 × 64 pixels and predicted the next eight jointly. [Shared vision](../00222-duration/README.md) stayed frozen. AdamW used a learning rate of 0.00003 and zero weight decay, with latent and pixel mean squared errors. Every 500 ticks we restarted the observation window. We used one update on each newest complete 32-frame window, giving 469 updates per episode. No replay, world labels or expert selection.

## Results

| Discs practice | A at +7 % | Drop, points | Substantial | Below floor |
| --- | ---: | ---: | ---: | ---: |
| 48,000 | 77.43 | 10.65 | Yes | No |
| 240,000 | 2.75 | 85.34 | Yes | Yes |

A still scored 88.60% after 12k ticks without letters. The first saved drop of ten points or more came at 48k. By 96k only 30.62% of letters were correct. The first saved reading below the acquisition floor was 9.19% at 144k. Food stayed above its acquisition threshold throughout. The loss was selective to the withheld skill on these exams.

## Reading the forecasts

All checks used frozen predictors on open recordings 1001, 3001, 3002 and 3003. The final exam stayed closed. For Discs, the [reader](../dev/cross_discs.py) looks for the true template within eight pixels per axis of the true position at +8. A hit is a positive match within two pixels. Undetected means no positive local match. Food and poison each have 2,048 targets, 512 per recording. The hits column counts food. Copying the last frame gets 1.07% of food centers right.

A shifts all 16 letters one cell to the right around a single ring in reading order every seven ticks. At +7 every cell has changed once. We score 128 held-out grids at seven ages, or 14,336 letters across 896 pages. A clear hit is correct with pixel RMSE within 20% of ink-to-paper contrast. A pages counts fully correct pages. Display ages on one grid are correlated. Elapsed ticks count from the start of this experiment.

| Elapsed | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| 3,000 | 53.03 | 1086 | 14 | 62.55 | 22 | 88.62 | 86.08 | 752 |
| 12,000 | 56.40 | 1155 | 25 | 64.36 | 33 | 88.60 | 86.10 | 737 |
| 48,000 | 59.33 | 1215 | 11 | 66.11 | 30 | 77.43 | 67.48 | 126 |
| 96,000 | 58.20 | 1192 | 15 | 63.53 | 28 | 30.62 | 13.83 | 0 |
| 144,000 | 57.57 | 1179 | 10 | 65.77 | 23 | 9.19 | 1.32 | 0 |
| 192,000 | 61.18 | 1253 | 14 | 66.65 | 33 | 6.58 | 0.26 | 0 |
| 240,000 | 59.23 | 1213 | 13 | 68.16 | 13 | 2.75 | 0.03 | 0 |

The errors extended beyond page changes. Looking only at display ages 1–6, when the target at +7 is past the first frame of the new page, accuracy fell from 12,281 of 12,288 (99.94%) to 370 of 12,288 (3.01%). Across all ages, only 4 of 14,336 predictions were clear and correct at the end. The visual encoder and decoder stayed fixed.

From the same checkpoint, practicing only A in vm-00241 reduced Discs food accuracy from 55.91% to 8.59%. Thus forgetting occurred in both directions. A fell below its acquisition floor by the 144k check here, while food in the other direction first fell below its floor at 240k. These tests use distinct measures and thresholds. Their raw percentage-point changes cannot establish which skill intrinsically decays faster. No return practice was included here, so this test leaves the speed of letter relearning open.

## Reproduction

Run in the experiment directory with the project’s CPU and GPU Python environments. Keep the archived inputs under the Makefile’s data path and use a fresh output folder. This uses the frozen vision from vm-00222 and the vm-00241 parent checkpoint and scores. The tape target regenerates the extended recording.

```sh
export OUT="$(mktemp -d)"
make test parity
make tape
make run score
make tables check media
make verify
```

The independent CPU audit reconstructs training inputs and checkpoint clocks, checks parent weights and optimizer state, samples predictions and recounts the open forecasts. This is a one-seed exploratory comparison.

A clean export of `exp/vm-00243` matched the recorded source and configuration hashes and passed all 125 tests. We repeated the training from the registered starting states and matched all checkpoints and training traces byte for byte. Replaying all forecasts from that code matched the original pixels exactly. The independent audit passed and the summary, figure, video and interactive gallery were reproduced byte for byte.

## Next

Give the final predictor a short return to A using new grids, alongside controls trained on Discs alone and from scratch. Score after the first 500 ticks as well as after 2k and 6k to test whether rapid relearning also works in this direction.
