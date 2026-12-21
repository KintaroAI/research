# vm-00247 · Can slow weights protect an acquired skill?

**Complete · 2026-12-21.** Source `exp/vm-00247` · [Plan](../tasks/00262-consolidate.md) · [Model and schedule](../dev/trace_train.py) · [Forecasts](../dev/cross_eval.py) · [Scores](../dev/trace_scores.py) · [Audit](../dev/trace_check.py) · [Makefile](Makefile)

**Fast and slow weights preserved Discs accuracy through 240,000 ticks of letter training without replay.** Food accuracy started at 55.91% and finished at 54.25% with both components active, 54.44% with slow weights alone and 8.64% with ordinary training. Both skills were familiar at the start.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00247/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00247/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00247/summary.json)

![Fixed open examples showing letter shifts at +7 and Discs at +8](images/forecast.png)

## Comparison

We started after both tasks had been acquired in [vm-00241](../00241-discs/README.md) at 960k and continued on A only for 240k ticks. The ordinary reference is [vm-00244 G240](../00244-reminders/README.md) immediately before its only return, using the same RTX 4090, the same predictor and moments at the same 900,480-step clock, and the same 480 A episodes for 225,120 updates. We also show the full ordinary trajectory from vm-00241, which used an RTX 3090.

We used the [vm-00239](../00239-extended-consolidating/README.md) update. At the fork the trained weights became the slow component, with the fast component zero. After each AdamW update to the combined weights, the slow component moved toward the candidate with a half-life of 3,000 updates. The remaining difference decayed with a 1,000-update half-life. Their sum became the next predictor. Slow-only forecasts use a copy of the slow weights rounded to float32. They are diagnostic. Training always used the combined weights, with no replay or reward signal.

We required at least a ten-point improvement in combined food accuracy at 240k over G240 while A lost at most five points relative to G240. The separate retention test allows at most ten points of food decline from the fork.

## Results

| A ticks | Ordinary food % | Combined food % | Slow food % | Ordinary A % | Combined A % | Slow A % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 55.91 | 55.91 | 55.91 | 88.09 | 88.09 | 88.09 |
| 3,000 | 56.84 | 56.40 | 56.15 | 87.21 | 87.50 | 87.83 |
| 12,000 | 56.84 | 56.59 | 56.64 | 87.11 | 87.33 | 87.42 |
| 48,000 | 53.12 | 56.93 | 57.32 | 87.41 | 87.41 | 87.35 |
| 96,000 | 44.73 | 55.71 | 56.59 | 87.22 | 87.19 | 87.35 |
| 144,000 | 33.64 | 56.64 | 56.05 | 88.46 | 87.44 | 87.28 |
| 192,000 | 18.70 | 55.62 | 55.37 | 89.60 | 88.14 | 87.75 |
| 240,000 | 8.59 | 54.25 | 54.44 | 89.49 | 87.63 | 87.47 |

Ordinary values in the table use vm-00241. At 240k the same-card G240 control scored 8.64% on food and 89.55% on A.

Both planned tests passed. Relative to the same GPU control, the combined predictor gained 45.61 percentage points on food and gave up 1.93 points on letters. Its food score fell just 1.66 points from the start. Each of the four recordings showed a gain of at least 42 points over the control. The slow weights alone scored four more food hits than the combined predictor at 240k, so the residual contributed little to the aggregate score at that point.

## Reading the forecasts

A single six-layer Transformer observes 24 grayscale frames of 64 × 64 pixels and predicts the next eight jointly. The [shared visual weights](../00222-duration/README.md) stay frozen. All training used the newest complete 32-frame window, one AdamW update at 0.00003 with zero weight decay on latent plus pixel mean squared error. Each 500-tick episode starts with a clean observation window and gives 469 updates. The predictor received no world labels.

On the four open recordings (1001, 3001, 3002 and 3003), the [motion reader](../dev/cross_discs.py) tests food and poison positions at +8. A hit is a positive template match within two pixels. Undetected means no positive match within eight pixels per axis of the true center. Each kind has 2,048 targets, 512 per recording. The hits column counts food targets. A shifts all 16 letters one place to the right in reading order every seven ticks. We measure exact letters at +7 across 128 grids and seven ages, giving 14,336 cells. Clear hits also require pixel RMSE within 20% of ink-to-paper contrast. The pages column counts fully correct grids out of 896. Ages of one grid are correlated. The final exam remains closed.

| Arm and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| Live 3,000 | 56.40 | 1155 | 18 | 62.60 | 23 | 87.50 | 86.14 | 761 |
| Live 12,000 | 56.59 | 1159 | 19 | 63.67 | 18 | 87.33 | 86.03 | 760 |
| Live 48,000 | 56.93 | 1166 | 17 | 64.06 | 18 | 87.41 | 86.18 | 762 |
| Live 96,000 | 55.71 | 1141 | 15 | 64.01 | 16 | 87.19 | 86.16 | 767 |
| Live 144,000 | 56.64 | 1160 | 13 | 63.28 | 17 | 87.44 | 86.27 | 766 |
| Live 192,000 | 55.62 | 1139 | 15 | 62.21 | 19 | 88.14 | 86.43 | 767 |
| Live 240,000 | 54.25 | 1111 | 15 | 61.67 | 17 | 87.63 | 86.32 | 767 |
| Slow 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| Slow 3,000 | 56.15 | 1150 | 18 | 62.06 | 22 | 87.83 | 86.31 | 766 |
| Slow 12,000 | 56.64 | 1160 | 18 | 63.13 | 20 | 87.42 | 86.19 | 768 |
| Slow 48,000 | 57.32 | 1174 | 18 | 64.21 | 16 | 87.35 | 86.20 | 767 |
| Slow 96,000 | 56.59 | 1159 | 15 | 64.65 | 16 | 87.35 | 86.22 | 768 |
| Slow 144,000 | 56.05 | 1148 | 13 | 63.18 | 16 | 87.28 | 86.20 | 768 |
| Slow 192,000 | 55.37 | 1134 | 14 | 62.55 | 17 | 87.75 | 86.27 | 768 |
| Slow 240,000 | 54.44 | 1115 | 17 | 61.13 | 16 | 87.47 | 86.24 | 768 |

Two additional checks help interpret the result. Of the 1,145 food targets the original predictor got right, the combined predictor kept 1,012 and gained 99 new hits. The slow weights alone kept 1,019. Ordinary G240 kept only 128. We paired hits by recording and frame using the [same food reader](../dev/cross_retention.py).

The combined predictor moved only about one third as far from the starting weights as G240. The Euclidean distances between the flattened predictor weights at the fork and at 240k were 10.02 for the combined predictor, 9.78 for slow weights alone and 30.20 for G240. This leaves a simple explanation open. Smaller persistent changes may suffice to protect Discs while rehearsing a familiar letter rule. We have yet to measure how much the method helps when the predictor must acquire a new skill.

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

A clean export of `exp/vm-00247` matched the recorded source and configuration hashes and passed all 153 tests. Repeating the full consolidation run reproduced all live and slow checkpoints and the training trace byte for byte. All forecasts, the summary, figure, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Compare with ordinary AdamW at a lower learning rate. A useful starting value is 0.0000075, one quarter of the current rate. Ignoring rounding, one AdamW increment followed by zero further increments leaves about a quarter of its size in the slow weights after the residual dies away. For a slow transfer fraction a = 1 − 2^(−1/3000), the residual multiplier is q = 2^(−1/750), so that fraction is a / (1 − q). Real gradients keep changing. Measure the actual weight distances and test learning a new rule while tracking the original skills.
