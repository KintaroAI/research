# vm-00249 · Can a smaller AdamW step protect Discs?

**Complete · 2026-12-21.** Source `exp/vm-00249` · [Plan](../tasks/00264-quarter.md) · [Training](../dev/balance_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/balance_scores.py) · [Audit](../dev/balance_check.py) · [Makefile](Makefile)

**Ordinary AdamW at a quarter of the usual learning rate preserved Discs as well as fast and slow weights in this test.** After 240k ticks of familiar letters, the lower rate scored 54.35% on food and the split predictor scored 54.25%. The difference was two hits out of 2,048. Ordinary training at the original rate finished at 8.64%.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00249/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00249/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00249/images/accuracy.png) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00249/summary.json)

![Accuracy by checkpoint on the open recordings](images/accuracy.png)

## Comparison

Quarter trained on exactly the 480 A episodes of [vm-00247](../00247-consolidate/README.md), from the same trained predictor with its AdamW state. We used ordinary AdamW at 0.0000075. For an isolated update in the fast and slow model, about a quarter persists after the fast component decays. This motivates the lower rate, though sequential gradients and Adam moments can differ. All arms here used the RTX 4090 and made 225,120 updates over 240k ticks without Discs practice.

Live uses the combined fast and slow weights trained at 0.00003 in vm-00247. The ordinary full-rate reference is [vm-00244 G240](../00244-reminders/README.md) immediately before its only return. Distance is the Euclidean norm of the change in the 2,699,200 predictor weights, with optimizer state excluded. At 240k, protection requires food within ten percentage points of the starting accuracy and A within five of G240. Competitive means at most five points behind Live on each measure.

## Results

| Training | Food % | A % | Distance from fork |
| --- | ---: | ---: | ---: |
| Ordinary | 8.64 | 89.55 | 30.20 |
| Quarter rate | 54.35 | 88.01 | 10.89 |
| Fast + slow | 54.25 | 87.63 | 10.02 |

Quarter passed both planned tests. Food accuracy fell 1.56 percentage points from 55.91% at the fork. Letter accuracy was 1.54 points below the full-rate ordinary endpoint and 0.38 above Live. The two protected predictors stayed close throughout training. Their food scores were within one point at every scheduled measurement.

## Reading the forecasts

![A and Discs targets with Quarter, Live and G240 predictions at selected checkpoints](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor had alternated A and Discs for 960k ticks, or 900,480 updates. It retained the original AdamW state at the fork. One six-layer Transformer sees 24 grayscale 64 × 64 frames and predicts the next eight together. The [shared visual system](../00222-duration/README.md) stays frozen. One update uses the newest complete window, with latent and pixel mean squared errors, zero weight decay and no world label. Each 500-tick episode starts a new window and gives 469 updates.

The four open recordings are 1001, 3001, 3002 and 3003. For food and poison we test 2,048 targets each at +8. A hit requires a positive template match within two pixels of the true center. Undetected means no positive match within eight pixels along each axis. Hits count food only. In A, all 16 letters move one place to the right in reading order every seven ticks. We count exact letters at +7 across 128 grids at seven display ages, or 14,336 cells. Clear hits also need pixel RMSE within 20% of ink-to-paper contrast. Pages count fully correct grids out of 896. Ages on one grid are correlated. We kept the final exam closed.

| Training and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| Quarter 3,000 | 56.64 | 1160 | 18 | 62.84 | 22 | 87.63 | 86.13 | 764 |
| Quarter 12,000 | 56.45 | 1156 | 17 | 63.67 | 19 | 87.76 | 86.22 | 762 |
| Quarter 48,000 | 56.93 | 1166 | 16 | 64.06 | 15 | 87.96 | 86.30 | 764 |
| Quarter 96,000 | 56.10 | 1149 | 15 | 63.48 | 13 | 87.86 | 86.45 | 767 |
| Quarter 144,000 | 56.01 | 1147 | 15 | 62.40 | 12 | 87.99 | 86.39 | 767 |
| Quarter 192,000 | 55.13 | 1129 | 16 | 60.99 | 12 | 88.69 | 86.73 | 768 |
| Quarter 240,000 | 54.35 | 1113 | 14 | 60.11 | 11 | 88.01 | 86.40 | 768 |

Quarter and Live each moved about a third as far from the shared starting weights as G240. A smaller ordinary learning rate therefore suffices to reproduce the earlier retention result on this schedule. Parameter distance is a description of the outcome. It does not identify the cause. The methods can still differ in how they respond to a novel rule or to much longer training. This experiment tested two familiar tasks on one seed.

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

A clean export of `exp/vm-00249` matched the recorded source and configuration hashes and passed all 190 tests. Repeating quarter-rate training reproduced every checkpoint and the training trace byte for byte. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Measure acquisition of a third rule from the same starting state. Compare the speed and retention of the three methods when minimizing the error actually requires a new response.
