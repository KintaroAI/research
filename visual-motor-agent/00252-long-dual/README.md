# vm-00252 · Does consolidation protect Discs for a million ticks?

**Complete · 2026-12-21.** Source `exp/vm-00252` · [Plan](../tasks/00267-long-dual.md) · [Training](../dev/balance_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/balance_scores.py) · [Audit](../dev/balance_check.py) · [Makefile](Makefile)

**Fast and slow weights delayed forgetting across a million ticks of letter training.** Food accuracy fell from 55.91% to 17.77% without replay. Ordinary training reached 0.20% over the same absence. The slow weights alone scored 18.21%. Both readings show a large loss of the original skill.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00252/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00252/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00252/images/accuracy.png) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00252/summary.json)

![Accuracy by checkpoint on the open recordings](images/accuracy.png)

## Comparison

We continued [vm-00247 Live](../00247-consolidate/README.md) from 240k ticks of A training, preserving its exact combined weights, float64 slow component, fast residual, optimizer moments and step 1,125,600. Long received the same 1,520 A episodes as [vm-00248 Main](../00248-long-gap/README.md) for another 760k ticks and 712,880 updates. Total absence from Discs was one million ticks. LongSlow evaluates the same model using just its slow weights rounded to float32. Only the combined predictor trained. No replay or return training.

Both trajectories used AdamW at 0.00003. Long ran on an RTX 4090 and Main on an RTX 3090. At 1M, preservation requires food within ten percentage points of the original fork and A within five. To count as an improvement over ordinary training, we required a food gain of at least ten points with A at most five points lower. The first recorded food floor violation includes checks in the parent runs.

## Results

| Total A ticks | Ordinary food % | Fast + slow food % | Slow food % | Ordinary A % | Fast + slow A % | Slow A % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 240,000 | 8.59 | 54.25 | 54.44 | 89.49 | 87.63 | 87.47 |
| 360,000 | 1.27 | 50.73 | 51.37 | 89.66 | 87.83 | 87.47 |
| 500,000 | 0.44 | 44.82 | 45.12 | 89.27 | 87.98 | 88.07 |
| 625,000 | 0.44 | 39.70 | 39.89 | 89.01 | 89.20 | 89.05 |
| 750,000 | 0.20 | 30.86 | 32.23 | 89.81 | 89.13 | 89.09 |
| 875,000 | 0.29 | 24.51 | 23.97 | 89.51 | 89.86 | 89.09 |
| 1,000,000 | 0.20 | 17.77 | 18.21 | 89.86 | 89.36 | 89.25 |

The combined predictor passed the improvement test and failed the preservation test. At one million ticks it gained 17.58 percentage points on food over Main while losing 0.50 points on A. Its food score was 38.13 points below the fork. Slow weights alone also missed the 45.91% floor. The first recorded scores below that floor occurred at 96k for ordinary training and 500k for both readings of the split predictor. The measurement intervals bound when these declines occurred.

## Reading the forecasts

![Targets and model predictions for the same held-out examples at selected checkpoints](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor had alternated A and Discs for 960k ticks, or 900,480 updates. It retained the original AdamW state at the fork. One six-layer Transformer sees 24 grayscale 64 × 64 frames and predicts the next eight together. The [shared visual system](../00222-duration/README.md) stays frozen. One update uses the newest complete window, with latent and pixel mean squared errors, zero weight decay and no world label. Each 500-tick episode starts a new window and gives 469 updates.

For fast and slow training the original predictor becomes the initial slow component with zero fast residual. Each time AdamW updates their sum, slow weights move toward the candidate with a half-life of 3,000 updates and the remaining residual decays with a half-life of 1,000 updates. The sum predicts the next example.

The four open recordings are 1001, 3001, 3002 and 3003. For food and poison we test 2,048 targets each at +8. A hit requires a positive template match within two pixels of the true center. Undetected means no positive match within eight pixels along each axis. Hits count food only. In A, all 16 letters move one place to the right in reading order every seven ticks. We count exact letters at +7 across 128 grids at seven display ages, or 14,336 cells. Clear hits also need pixel RMSE within 20% of ink-to-paper contrast. Pages count fully correct grids out of 896. Ages on one grid are correlated. We kept the final exam closed.

Times include the first 240k ticks of A.

| Training and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long 240,000 | 54.25 | 1111 | 15 | 61.67 | 17 | 87.63 | 86.32 | 767 |
| Long 360,000 | 50.73 | 1039 | 20 | 57.62 | 21 | 87.83 | 86.36 | 768 |
| Long 500,000 | 44.82 | 918 | 24 | 52.44 | 29 | 87.98 | 86.48 | 767 |
| Long 625,000 | 39.70 | 813 | 41 | 48.68 | 51 | 89.20 | 87.07 | 768 |
| Long 750,000 | 30.86 | 632 | 51 | 43.65 | 63 | 89.13 | 87.11 | 768 |
| Long 875,000 | 24.51 | 502 | 90 | 38.28 | 97 | 89.86 | 87.33 | 767 |
| Long 1,000,000 | 17.77 | 364 | 125 | 32.67 | 132 | 89.36 | 87.03 | 768 |
| LongSlow 240,000 | 54.44 | 1115 | 17 | 61.13 | 16 | 87.47 | 86.24 | 768 |
| LongSlow 360,000 | 51.37 | 1052 | 19 | 58.11 | 21 | 87.47 | 86.18 | 768 |
| LongSlow 500,000 | 45.12 | 924 | 25 | 53.12 | 29 | 88.07 | 86.59 | 768 |
| LongSlow 625,000 | 39.89 | 817 | 38 | 48.44 | 51 | 89.05 | 87.00 | 765 |
| LongSlow 750,000 | 32.23 | 660 | 55 | 43.95 | 64 | 89.09 | 86.96 | 768 |
| LongSlow 875,000 | 23.97 | 491 | 86 | 38.09 | 96 | 89.09 | 87.03 | 768 |
| LongSlow 1,000,000 | 18.21 | 373 | 120 | 33.01 | 126 | 89.25 | 86.91 | 768 |

The combined predictor placed 364 food targets correctly, compared with 373 for the slow weights and four for ordinary training. Slow and combined scores were within 1.37 percentage points of each other at all seven checkpoints. Removing the fast residual at evaluation did little to restore performance. This differs from [the immediate effect of replay](../00251-dual-replay/README.md), where the last replay visit left the slow score essentially unchanged while the combined score fell.

At 240k, [ordinary quarter-rate AdamW](../00249-quarter/README.md) nearly matched the split predictor. We have no quarter-rate control at one million ticks. These results measure the ability to predict without further practice. They cannot tell us how quickly the missing skill would return.

## Reproduction

Use the project CPU and GPU Python environments and the archived parent outputs. From this directory use a fresh destination.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/balance_plot.py --out "$OUT"
```

The independent audit regenerates training histories, checks starting weights, optimizer state and clocks, samples losses and forecasts and recounts the open scores. These results are exploratory and use one training seed.

A clean export of `exp/vm-00252` matched the recorded source and configuration hashes and passed all 190 tests. We audited the saved 760k continuation, independently repeated the first 32 updates and regenerated all the slow-only checkpoints. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Continue quarter-rate AdamW and both replay methods to one million letter ticks. Match replay exposure between replay arms. Use the same evaluation times and measure both components immediately before and after each visit.
