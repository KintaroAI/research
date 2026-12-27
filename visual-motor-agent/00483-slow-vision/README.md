# vm-00483 · Can slower vision updates protect old forecasts?

**Complete · 2026-12-27** · Source `exp/vm-00483` · [Plan](../tasks/00498-slow-vision.md) · [Training](../dev/slow_vision.py) · [Scoring](../dev/slow_vision_score.py) · [Check](../dev/slow_vision_verify.py) · [Reproduce](Makefile)

**Neither slower rate preserved both old forecasts while learning to reconstruct the
cursor board.** At one hundredth of the usual rate, 500 updates left letter prediction
near its original level. Food prediction already fell from 55.91% to 44.58%, even
though vision could locate all 2,048 food targets when shown the answers. At 3,000
updates food prediction was 11.38% and only 194 of 1,224 cursor clips passed the
layout test. All 194 had separate objects and no obstacle.

[Compare the same inputs at each rate](/home/user/data/research/visual-motor-agent/exp_00483/comparison.html)
· [Watch the 24-second video](/home/user/data/research/visual-motor-agent/exp_00483/videos/forecast.mp4)
· [Scores](/home/user/data/research/visual-motor-agent/exp_00483/summary.json)
· [Paired outcomes](/home/user/data/research/visual-motor-agent/exp_00483/outcomes.npz)

![Matched examples after 500 updates with pooled scores](images/forecast.png)

The first two rows use one example from open recording 1001. The third shows an
independent cursor board. The numbers pool all cases. The letter example starts at
display age zero, the hardest age for the original model (347 of 2,048 letters correct).
The viewer also shows what happens when the visual modules see the true future.

## Comparison

[vm482](../00482-vision-drift/README.md) showed that specializing vision on cursor
boards could break a frozen predictor. Here we changed only the visual learning rate.
Two copies of the original [vm222](../00222-duration/README.md) encoder and decoder
continued the [vm437 Clean](../00437-board-vision/README.md) task with fresh AdamW at
0.00003 or 0.000003. Both used the same first batches of the archived 20,000-step
schedule, seed 45201, batch 48, fixed command patterns and pixel plus edge loss.
The old worlds never contributed updates. Original and standard-rate (0.0003) weights
came from the archives. Their reconstructed cursor pixels and old forecast, reconstruction
and still endpoints matched the archived arrays exactly before training.

We asked whether a single pair of visual modules could meet **both** requirements
at 3,000 updates, also checking at 500.

- **Keep the forecasts.** Lose less than ten percentage points on each of A and food.
- **Learn the boards.** Recover every object on all four frames in at least 95% of clips.
  Achieve at least 75% of the standard-rate reduction in each of two errors, comparing
  the same update count.

We stopped 0.1× after 500 updates. Food lost 43.99 points overall and 40.23 to
46.48 points in individual recordings, passing the early stop thresholds of at
least 30 overall and 20 in each recording. Its 3,000-step outcome is unknown.
The 0.01× run continued without restarting its optimizer. The archived 1× run
already existed at both checkpoints.

## Predictions and two controls

One frozen [vm241](../00241-discs/README.md) Transformer at 960,000 ticks predicted
eight frames from the previous 24. We counted correct A glyphs at +7 on 128 pages
at seven ages (14,336 cells) and solid food centers within two pixels at +8 on
1,024 Discs histories (2,048 targets). Each row used its own matched visual pair.
Reconstruction separately encodes the true future with that pair. Still holds
the latest reconstructed observation. All values below are percentages.

| Vision | A forecast | A reconstruction | A still | Food forecast | Food reconstruction | Food still |
|---|---:|---:|---:|---:|---:|---:|
| Original | 88.09 | 89.57 | 0.15 | 55.91 | 100.00 | 1.03 |
| 1× at 500 | 53.53 | 85.74 | 0.13 | 1.61 | 96.97 | 1.17 |
| 0.1× at 500 | 78.71 | 87.03 | 0.18 | 11.91 | 98.83 | 1.07 |
| 0.01× at 500 | 87.62 | 88.88 | 0.13 | 44.58 | 100.00 | 1.07 |
| 1× at 3,000 | 26.05 | 79.99 | 0.38 | 1.81 | 96.48 | 1.12 |
| 0.01× at 3,000 | 77.29 | 87.15 | 0.19 | 11.38 | 98.73 | 1.03 |

At 0.01× and 500, both the template reader and the alternate center check found all
food centers in the reconstructed true future. The nearby painted area ratio still
fell from 1.033 to 0.899, so preserved location scores conceal a change in appearance.
The food forecast lost 232 hits, or 11.33 points. Omitting any one recording gives
10.22 to 12.11 points lost. The 0.1× letter loss of 9.375 points was just inside the
limit, with a 10.07-point loss on recording 1001 alone. At 0.01× and 3,000 the letter
loss of 10.79 points exceeded the limit on all four recordings individually.

## New cursor boards

The probe has 612 held-out layouts each shown twice, with and without a lit command.
Each clip repeats a clean static board over four frames. Exact clips require the
cursor, goal and obstacle assignment on every tile to match the sharp templates.
Original's zero reflects failure on this strict test. Some locations can still be
visible through blur. The two continuous errors measure signed contrast differences
across strong board edges and pixel differences on occupied tiles, respectively.
Both are mean absolute errors in grayscale units. Gains divide each error reduction
from Original by the reduction at 1×.

| Vision | Exact clips | Exact % | Edge error | Tile error | Edge gain % | Tile gain % |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0.00 | 160.75 | 54.26 | – | – |
| 1× at 500 | 1222 | 99.84 | 23.15 | 13.76 | 100.00 | 100.00 |
| 0.1× at 500 | 710 | 58.01 | 78.78 | 36.05 | 59.57 | 44.97 |
| 0.01× at 500 | 0 | 0.00 | 144.69 | 51.30 | 11.68 | 7.33 |
| 1× at 3,000 | 1224 | 100.00 | 9.40 | 6.02 | 100.00 | 100.00 |
| 0.01× at 3,000 | 194 | 15.85 | 95.10 | 40.34 | 43.38 | 28.86 |

The table below separates exact layout counts for no obstacle, one obstacle and
cursor on goal. The brightest square gave the right command on every lit clip,
including Original. All 612 original lights fell below the absolute brightness
threshold, compared with zero after any adaptation. No unlit clip triggered a
false light. Command error is the mean absolute pixel error on the lit square.

| Vision | Clear / 360 | Blocked / 720 | Overlap / 144 | Commands / 612 | False lights / 612 | Command error |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 612 | 0 | 106.36 |
| 1× at 500 | 360 | 720 | 142 | 612 | 0 | 52.26 |
| 0.1× at 500 | 327 | 379 | 4 | 612 | 0 | 54.63 |
| 0.01× at 500 | 0 | 0 | 0 | 612 | 0 | 70.94 |
| 1× at 3,000 | 360 | 720 | 144 | 612 | 0 | 50.50 |
| 0.01× at 3,000 | 194 | 0 | 0 | 612 | 0 | 55.30 |

## What changed in the predictions?

These are matched forecast targets. Kept means correct both before and after.
Lost and gained count changes of correctness in opposite directions.

| Vision | A kept | A lost | A gained | Food kept | Food lost | Food gained |
|---|---:|---:|---:|---:|---:|---:|
| Original | 12628 | 0 | 0 | 1145 | 0 | 0 |
| 1× at 500 | 7671 | 4957 | 3 | 13 | 1132 | 20 |
| 0.1× at 500 | 11229 | 1399 | 55 | 196 | 949 | 48 |
| 0.01× at 500 | 12424 | 204 | 137 | 786 | 359 | 127 |
| 1× at 3,000 | 3727 | 8901 | 8 | 16 | 1129 | 21 |
| 0.01× at 3,000 | 11035 | 1593 | 46 | 190 | 955 | 43 |

The alternate food [center rule](../dev/twins.py) averages near-best shifts and can
score higher or lower than the single best template. Missing means no positive
local match. Area compares nearby food-like pixels with the true shape. Poison
counts the checkered discs within two pixels. Clear letters also meet the vm482
pixel tolerance. Pages require all 16 letters correct. All columns except Area
and Pages are forecast percentages.

| Vision | Food center | Missing | Area | Poison | Clear letters | Pages / 896 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 55.62 | 0.93 | 1.05 | 61.62 | 86.10 | 761 |
| 1× at 500 | 1.61 | 34.28 | 0.54 | 11.47 | 32.39 | 157 |
| 0.1× at 500 | 11.67 | 32.57 | 0.56 | 18.02 | 75.38 | 578 |
| 0.01× at 500 | 44.58 | 3.37 | 0.79 | 49.61 | 85.09 | 700 |
| 1× at 3,000 | 1.51 | 33.50 | 0.56 | 14.06 | 1.09 | 0 |
| 0.01× at 3,000 | 11.08 | 39.70 | 0.52 | 16.60 | 74.15 | 564 |

Forecast counts by open recording use 3,584 glyphs and 512 food targets per column.

| Vision | A 1001 | A 3001 | A 3002 | A 3003 | Food 1001 | Food 3001 | Food 3002 | Food 3003 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 3150 | 3159 | 3152 | 3167 | 282 | 270 | 294 | 299 |
| 1× at 500 | 1918 | 1906 | 1907 | 1943 | 6 | 11 | 3 | 13 |
| 0.1× at 500 | 2789 | 2834 | 2806 | 2855 | 63 | 64 | 56 | 61 |
| 0.01× at 500 | 3123 | 3145 | 3135 | 3158 | 228 | 224 | 219 | 242 |
| 1× at 3,000 | 947 | 916 | 939 | 933 | 8 | 11 | 11 | 7 |
| 0.01× at 3,000 | 2732 | 2794 | 2759 | 2796 | 55 | 53 | 62 | 63 |

## Limits and next test

At 500 steps a smaller rate left more forecast hits and less cursor improvement.
At 3,000 the slowest setting still lost 44.53 food points despite obtaining less
than half the standard improvement on either continuous board measure. These
comparisons hold update count fixed. They cannot establish how much retention
would remain at equal reconstruction quality. This was one schedule with correlated
examples, open probes and no updating predictor. It measures interface compatibility
and static reconstruction. We have no evidence here about cursor play or how a
predictor would adapt to changing vision.

A next test could keep both visual pairs and let the error on recent observed pixels
choose between them. This would cost another visual pair and extra reconstruction
work. Check whether this preserves old forecasts and new boards before training
another model.

## Reproduction

Use the tag and the archives under `~/data/research/visual-motor-agent/` for vm222,
vm241, vm437 and vm482. Use the vm437 GPU environment (RTX 3090, PyTorch 2.14.1+cu130,
CUDA 13.0, deterministic algorithms, FP32) and the CPU environment in the topic
instructions. Run from this directory with a fresh output path.

```sh
make test
make run OUT=/tmp/vm483-reproduce CARD=0
```

[Training](../dev/slow_vision.py) verifies file digests, the full schedule and visual
inputs. The predictor stayed frozen and its final parameter vector exactly matched
the initial vector. Only the two slower runs trained. The [independent check](../dev/slow_vision_verify.py)
regenerated the schedule, held-out cursor cases and open histories. It recounted
all board and forecast outcomes, checked optimizer ages and moments and reproduced
all stop and joint decisions. Sampled CPU forecasts and cursor reconstructions
agreed with the GPU within one gray level. The [viewer generator](../dev/slow_vision_media.py)
uses the first old-world example from each recording and fixed cursor clips
792, 1152, 180 and 612. The original archives and the closed exam were left untouched.
