# vm-00242 · What did the predictor remember about Discs?

**Complete · 2026-12-21.** Source `exp/vm-00242` · [Plan](../tasks/00257-recall.md) · [Training](../dev/recall_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/recall_scores.py) · [Audit](../dev/recall_check.py) · [Makefile](Makefile)

**Prior Discs training left a large relearning advantage in the predictor weights.** After resetting AdamW, the previously trained predictor rose from 8.59% to 43.31% on food centers in its first 500 ticks back. By 2k it reached 48.97%. The equally trained letters-only predictor reached 1.46%, and the fresh predictor reached 1.07%.

[Explore the forecasts](/home/user/data/research/visual-motor-agent/exp_00242/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00242/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00242/summary.json)

![Fixed examples of letter shifts at +7 and moving Discs at +8](images/forecast.png)

## Comparison

Three starting points received the same next 6,000 frames from the [vm-00196](../00196-returns/README.md) seed 1 recording, indices 480,000 through 485,999. These are the exact return frames in [vm-00241](../00241-discs/README.md). Each arm had 12 episodes and 5,628 updates. All three started with AdamW step zero and empty first and second moments.

- **Experienced** used the vm-00241 predictor at tick 1,200,000, just before Discs returned. It had practiced shifts and Discs alternately for 960k ticks, then shifts alone for 240k ticks.
- **Letters** used [vm-00240](../00240-substitution/README.md) at tick 1,200,000. It had practiced the same shifts at the same times, with letter substitutions in place of Discs.
- **Fresh** used the original seed 1 predictor before any training. All arms shared frozen vision that had already seen Discs. Only Experienced had trained the predictor on Discs.

At 2,000 ticks we required Experienced to lead both controls by at least ten percentage points on food accuracy **and** by ten points on improvement from each arm's own start. This separates an early learning advantage from a higher starting score. The two trained predictors came from different GPU models. Each return was run on the same RTX 3090.

One six-layer Transformer saw 24 grayscale frames of 64 × 64 pixels and predicted the next eight jointly. [Shared vision](../00222-duration/README.md) stayed frozen. AdamW used a learning rate of 0.00003 and zero weight decay, with latent and pixel mean squared errors. Every 500 ticks we restarted the observation window. We used one update on each newest complete 32-frame window, giving 469 updates per episode. No replay, world labels or expert selection.

## Results

| Control | Food at 2k % | Gain, points | Experienced lead, points | Extra gain, points |
| --- | ---: | ---: | ---: | ---: |
| Letters | 1.46 | 0.63 | 47.51 | 39.75 |
| Fresh | 1.07 | 0.05 | 47.90 | 40.33 |

Experienced gained 40.38 points in 2k ticks. Both its score and its gain cleared the required margins over both controls. One 500-tick episode had already brought 887 of 2,048 targets within tolerance, up from 176. Its A accuracy stayed above 89% at all five checks. The return did not fully restore the old Discs score of 55.91%.

## Reading the forecasts

All checks used frozen predictors on open recordings 1001, 3001, 3002 and 3003. The final exam stayed closed. For Discs, the [reader](../dev/cross_discs.py) looks for the true template within eight pixels per axis of the true position at +8. A hit is a positive match within two pixels. Undetected means no positive local match. Food and poison each have 2,048 targets, 512 per recording. The hits column counts food. Copying the last frame gets 1.07% of food centers right.

A shifts all 16 letters one cell to the right around a single ring in reading order every seven ticks. At +7 every cell has changed once. We score 128 held-out grids at seven ages, or 14,336 letters across 896 pages. A clear hit is correct with pixel RMSE within 20% of ink-to-paper contrast. A pages counts fully correct pages. Display ages on one grid are correlated. Elapsed ticks count from the start of this experiment.

| Arm | Elapsed | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Experienced | 0 | 8.59 | 176 | 500 | 21.97 | 225 | 89.49 | 87.05 | 765 |
| Experienced | 500 | 43.31 | 887 | 47 | 45.02 | 96 | 89.66 | 87.10 | 764 |
| Experienced | 1,000 | 45.26 | 927 | 37 | 48.49 | 80 | 89.45 | 86.93 | 763 |
| Experienced | 2,000 | 48.97 | 1003 | 58 | 53.08 | 117 | 89.79 | 86.86 | 755 |
| Experienced | 6,000 | 49.46 | 1013 | 28 | 56.05 | 66 | 89.53 | 85.60 | 730 |
| Letters | 0 | 0.83 | 17 | 321 | 2.64 | 227 | 88.56 | 86.52 | 768 |
| Letters | 500 | 0.63 | 13 | 1103 | 4.64 | 922 | 86.92 | 85.09 | 742 |
| Letters | 1,000 | 0.88 | 18 | 534 | 7.32 | 289 | 86.75 | 84.34 | 720 |
| Letters | 2,000 | 1.46 | 30 | 1258 | 8.64 | 915 | 87.17 | 84.51 | 713 |
| Letters | 6,000 | 4.49 | 92 | 820 | 13.38 | 459 | 86.87 | 83.19 | 629 |
| Fresh | 0 | 1.03 | 21 | 0 | 2.39 | 0 | 0.17 | 0.05 | 0 |
| Fresh | 500 | 1.03 | 21 | 0 | 2.05 | 0 | 0.22 | 0.08 | 0 |
| Fresh | 1,000 | 1.07 | 22 | 0 | 2.15 | 0 | 0.21 | 0.08 | 0 |
| Fresh | 2,000 | 1.07 | 22 | 0 | 2.05 | 0 | 0.20 | 0.08 | 0 |
| Fresh | 6,000 | 1.07 | 22 | 0 | 2.05 | 0 | 0.21 | 0.08 | 0 |

With the inherited optimizer in vm-00241 the same predictor and return stream reached 48.10% at 2k and 49.32% at 6k. With reset AdamW the scores were 48.97% and 49.46%. Inherited optimizer state was unnecessary for the rebound in this case. The small differences give little evidence for an advantage to either optimizer choice.

All three predictors saw the same return pixels through the same frozen visual system. The weights carried useful information even after food accuracy had fallen below the acquisition floor. Training for just as long on the two letter worlds gave little of that early benefit. This comparison cannot locate the information inside the Transformer, establish that the entire motion skill survived or distinguish motion knowledge from familiarity with Discs appearance.

## Reproduction

Run in the experiment directory with the project’s CPU and GPU Python environments. Keep the archived inputs under the Makefile’s data path and use a fresh output folder. This uses the frozen vision from vm-00222, the vm-00196 Discs tape and both parent checkpoints from vm-00240 and vm-00241.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The independent CPU audit reconstructs training inputs and checkpoint clocks, checks parent weights and optimizer state, samples predictions and recounts the open forecasts. This is a one-seed exploratory comparison.

A clean export of `exp/vm-00242` matched the recorded source and configuration hashes and passed all 125 tests. We repeated the training from the registered starting states and matched all checkpoints and training traces byte for byte. Replaying all forecasts from that code matched the original pixels exactly. The independent audit passed and the summary, figure, video and interactive gallery were reproduced byte for byte.

## Next

From saved checkpoints at increasing lengths of letter practice, measure both unaided Discs accuracy and the gain from a fixed 500-tick return. Include an equally difficult motion task with different objects to test how specific the advantage is to Discs.
