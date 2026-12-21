# vm-00246 · Can old Discs episodes replace new visits?

**Complete · 2026-12-21.** Source `exp/vm-00246` · [Plan](../tasks/00261-replay.md) · [Model and schedule](../dev/trace_train.py) · [Forecasts](../dev/cross_eval.py) · [Scores](../dev/trace_scores.py) · [Audit](../dev/trace_check.py) · [Makefile](Makefile)

**Stored episodes kept much of the Discs skill available during 240k letter ticks without any new Discs footage.** The lowest pre-visit food score was 41.65% with replay, 45.36% with equally spaced new experience and 8.64% when all Discs practice waited until the end. Replay met the five-point comparison with fresh visits but fell short of the 45.91% protection floor.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00246/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00246/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00246/summary.json)

![Fixed open examples showing letter shifts at +7 and Discs at +8](images/forecast.png)

## Comparison

We repeated the six-visit G40 schedule from [vm-00244](../00244-reminders/README.md) on the same RTX 4090. Every 40k letter ticks, the predictor trained on two full 500-frame Discs episodes from the earlier alternation. The replay buffer was the stored seed 1 recording in [vm-00196](../00196-returns/README.md). We selected twelve episodes without replacement from the first 960. The zero-based episode numbers in replay order were 357, 735, 844, 326, 173, 536, 771, 723, 280, 455, 541 and 236.

Replay and G40 started from the same [vm-00241](../00241-discs/README.md) 960k checkpoint with AdamW state. Each used the same 240k A ticks and 6k Discs ticks of practice for 230,748 updates. Replay used only previously observed Discs frames. G40 used the next 6k new frames. G240 used those new frames in a single visit after all letter practice.

We compare the lowest pre-visit food score with G40 and G240. Replay is competitive within five points of G40 or higher. Protection requires at least ten points above G240 and at most ten points below the starting food score. Both conditions require A at every check to remain within five points of its starting score or higher. The endpoint includes the final visit and is reported separately.

## Results

| Schedule | 40k A | 80k A | 120k A | 160k A | 200k A | 240k A | After final visit | Min A % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 55.03 | 51.27 | 45.90 | 45.51 | 41.65 | 43.60 | 46.68 | 87.01 |
| G40 | 55.03 | 49.95 | 51.46 | 45.36 | 45.41 | 45.95 | 44.82 | 86.96 |
| G240 | — | — | — | — | — | 8.64 | 49.41 | 88.09 |

Columns labeled in A ticks give food accuracy in percent immediately before each Discs visit. Min A includes every checkpoint.

Stored replay raised the worst pre-visit food score by 33.01 points over the uninterrupted gap. Its minimum was 3.71 points below the minimum with new visits. Letter accuracy never fell below 87.01%, comfortably above the 83.09% requirement. The lowest replay score occurred before visit five, after 200k letter ticks and 4k replay ticks. The strict protection test failed because that score was 14.26 points below the starting 55.91%.

## Reading the forecasts

A single six-layer Transformer observes 24 grayscale frames of 64 × 64 pixels and predicts the next eight jointly. The [shared visual weights](../00222-duration/README.md) stay frozen. All training used the newest complete 32-frame window, one AdamW update at 0.00003 with zero weight decay on latent plus pixel mean squared error. Each 500-tick episode starts with a clean observation window and gives 469 updates. The predictor received no world labels.

On the four open recordings (1001, 3001, 3002 and 3003), the [motion reader](../dev/cross_discs.py) tests food and poison positions at +8. A hit is a positive template match within two pixels. Undetected means no positive match within eight pixels per axis of the true center. Each kind has 2,048 targets, 512 per recording. The hits column counts food targets. A shifts all 16 letters one place to the right in reading order every seven ticks. We measure exact letters at +7 across 128 grids and seven ages, giving 14,336 cells. Clear hits also require pixel RMSE within 20% of ink-to-paper contrast. The pages column counts fully correct grids out of 896. Ages of one grid are correlated. The final exam remains closed.

| Arm and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| Replay 40,000 | 55.03 | 1127 | 17 | 63.13 | 18 | 87.42 | 86.24 | 762 |
| Replay 81,000 | 51.27 | 1050 | 19 | 58.20 | 18 | 87.01 | 86.09 | 768 |
| Replay 122,000 | 45.90 | 940 | 37 | 58.30 | 29 | 87.70 | 86.27 | 759 |
| Replay 163,000 | 45.51 | 932 | 25 | 56.64 | 27 | 88.68 | 86.98 | 764 |
| Replay 204,000 | 41.65 | 853 | 44 | 56.54 | 52 | 88.99 | 86.97 | 768 |
| Replay 245,000 | 43.60 | 893 | 48 | 49.41 | 90 | 89.52 | 87.22 | 765 |
| Replay 246,000 | 46.68 | 956 | 46 | 54.54 | 82 | 89.25 | 87.07 | 761 |

The 480 letter episode hashes matched G40 in order. Before the first post-fork Discs visit, both schedules produced identical predictor weights and AdamW moments at the fork and after 40k letter ticks. At the final pre-visit test replay scored 43.60% versus 45.95% with new experience. After the last visit replay reached 46.68%, compared with 44.82% for G40. The small endpoint reversal is inconclusive. G240 finished highest after its single uninterrupted 6k return.

The replay arm used the same number of updates as both controls. The replayed frames account for 6,000 of 246,000 training ticks, or 2.44%. They occupied dedicated training windows. These results do not show whether individual reminders scattered through a live stream would work equally well. Only one seed and one random draw of old episodes were tested.

## Reproduction

From this experiment directory use the project’s CPU and GPU Python environments. The Makefile points to the archived parent results. Use a fresh output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The independent CPU audit checks predictor sources and scores, reconstructs relevant inputs, replays sampled predictions and recounts all saved forecasts. This is an exploratory result from one seed.

A clean export of `exp/vm-00246` matched the recorded source and configuration hashes and passed all 153 tests. Repeating the full replay run reproduced all checkpoints and the training trace byte for byte. All forecasts, the summary, figure, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Compare fixed replay with an adaptive rule that schedules a visit when forecasts on a small reserved set of stored examples degrade. Exclude open evaluation recordings from that rule and keep the total replay budget fixed.
