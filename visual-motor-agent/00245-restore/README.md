# vm-00245 · Can restoring a single block bring Discs back?

**Complete · 2026-12-21.** Source `exp/vm-00245` · [Plan](../tasks/00260-restore.md) · [Model and schedule](../dev/trace_train.py) · [Forecasts](../dev/cross_eval.py) · [Scores](../dev/trace_scores.py) · [Audit](../dev/trace_check.py) · [Makefile](Makefile)

**Restoring just the first Transformer block brought food accuracy from 8.59% to 23.39% without a single update.** This recovered 31.27% of the gap to the original 55.91%. Letter accuracy fell by 0.31 percentage points. Only the first block met the ten-point improvement criterion. No individual group recovered half the gap.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00245/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00245/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00245/summary.json)

![Fixed open examples showing letter shifts at +7 and Discs at +8](images/forecast.png)

## Comparison

We compared the same [vm-00241](../00241-discs/README.md) predictor at tick 960,000 after alternating letter shifts and moving Discs, and at tick 1,200,000 after another 240,000 ticks on letters alone. Every intervention started from the latter weights. We replaced exactly one group with its original values at 960k. No training took place. The eight groups are disjoint and cover all 2,699,200 predictor parameters.

Each of the six numbered blocks includes its attention, feed-forward layers and two normalizations. Input includes the input projection, time and space embeddings and blank token. Output includes the output projection and final normalization. These are parts of the Transformer. The shared visual encoder and decoder remained unchanged.

The recovery percentage divides the change in food accuracy by the pre-gap minus post-gap food score. We required a gain of at least ten percentage points for substantial recovery, and separately tested recovery of half the gap. Both require A to lose no more than five points versus the post-gap predictor. Negative changes stay in the comparison.

## Results

| Restore | Parameters | Food % | Gain, points | Gap recovered % | A % | A drop, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block 1 | 444,864 | 23.39 | 14.79 | 31.27 | 89.17 | 0.31 |
| Block 2 | 444,864 | 14.50 | 5.91 | 12.49 | 88.41 | 1.08 |
| Block 3 | 444,864 | 11.52 | 2.93 | 6.19 | 86.49 | 3.00 |
| Block 4 | 444,864 | 13.33 | 4.74 | 10.01 | 89.77 | -0.28 |
| Block 5 | 444,864 | 10.50 | 1.90 | 4.02 | 89.75 | -0.27 |
| Block 6 | 444,864 | 8.20 | -0.39 | -0.83 | 89.28 | 0.21 |
| Input | 17,280 | 15.48 | 6.88 | 14.55 | 87.63 | 1.86 |
| Output | 12,736 | 11.82 | 3.22 | 6.81 | 85.82 | 3.67 |

Block 1 produced 303 additional food hits in aggregate. It had the largest food improvement on each of the four recordings. Hits changed from 36 to 127, 42 to 107, 44 to 124 and 54 to 121, each out of 512. Restoring the input group gave the second largest improvement, 6.88 points, using just 17,280 parameters (0.64% of the predictor). The six blocks have identical parameter counts and very different effects.

## Reading the forecasts

A single six-layer Transformer observes 24 grayscale frames of 64 × 64 pixels and predicts the next eight jointly. The [shared visual weights](../00222-duration/README.md) stay frozen. The two controls and all replacements use exactly the same histories.

On the four open recordings (1001, 3001, 3002 and 3003), the [motion reader](../dev/cross_discs.py) tests food and poison positions at +8. A hit is a positive template match within two pixels. Undetected means no positive match within eight pixels per axis of the true center. Each kind has 2,048 targets, 512 per recording. Hits counts food. A shifts all 16 letters one place to the right in reading order every seven ticks. We measure exact letters at +7 across 128 grids and seven ages, giving 14,336 cells. Clear hits also require pixel RMSE within 20% of ink-to-paper contrast. Pages counts fully correct grids out of 896. Ages of one grid are correlated. The final exam remains closed.

| Predictor | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| After gap | 8.59 | 176 | 500 | 21.97 | 225 | 89.49 | 87.05 | 765 |
| Block 1 | 23.39 | 479 | 386 | 27.39 | 249 | 89.17 | 86.75 | 756 |
| Block 2 | 14.50 | 297 | 240 | 29.39 | 159 | 88.41 | 83.27 | 600 |
| Block 3 | 11.52 | 236 | 473 | 25.00 | 211 | 86.49 | 85.69 | 757 |
| Block 4 | 13.33 | 273 | 329 | 25.93 | 163 | 89.77 | 87.25 | 768 |
| Block 5 | 10.50 | 215 | 388 | 25.83 | 156 | 89.75 | 87.52 | 768 |
| Block 6 | 8.20 | 168 | 233 | 25.15 | 106 | 89.28 | 86.43 | 701 |
| Input | 15.48 | 317 | 540 | 21.73 | 266 | 87.63 | 86.23 | 757 |
| Output | 11.82 | 242 | 650 | 23.10 | 350 | 85.82 | 79.07 | 525 |
| Before gap | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |

There is no single ranking across all outcomes. Block 2 gave the best poison score among the replacements. Restoring block 6 reduced food nondetections from 500 to 233 while slightly lowering center accuracy. A visible local match can still be misplaced.

Block 1 is a promising place to intervene. Restoring the block could recover information within it, change how later blocks use their inputs, or both. This test cannot distinguish those effects or identify a unique memory location. Recovery fractions for different groups cannot be added. The group sizes come from the original predictor layout and each hybrid was checked against both parent tensors.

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

A clean export of `exp/vm-00245` matched the recorded source and configuration hashes and passed all 153 tests. Rebuilding the ten frozen predictors reproduced each checkpoint exactly. All forecasts, the summary, figure, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Compare restoration of the input group and first block together with each alone. Split the first block into attention, feed-forward and normalization parameters to test which changes matter most. Check the reverse intervention as well, replacing just that group in the pre-gap predictor with its post-gap values.
