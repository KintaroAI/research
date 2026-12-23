# vm-00394 · Does finer future timing help moving objects?

**Complete · 2026-12-22.** Source `exp/vm-00394` · [Plan](../tasks/00409-motiontime.md) · [Training](../dev/motiontime.py) · [Forecasts](../dev/motiontime_eval.py) · [Scoring](../dev/motiontime_scores.py) · [Media](../dev/motiontime_media.py) · [Makefile](Makefile)

**One future frame per grid lowered average pixel error but made the important moving objects harder to predict.** Eight ticks ahead, food accuracy dropped from 22.13% to 15.36% and ball accuracy from 24.46% to 8.67%. The four-frame model won on both at all six late checks. The [letter improvement](../00392-cliptime/README.md) did not carry over to these motion tasks.

[Compare forecasts and reconstructions frame by frame](/home/user/data/research/visual-motor-agent/exp_00394/comparison.html) on 32 fixed examples from each world.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00394/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00394/summary.json)

![Motion accuracy with one and four frames per grid and reconstruction from the true future](images/accuracy.png)

## The test

We continued T8 on Discs and T10 on Breakout, the leaders on food and ball at the final [vm-00391](../00391-tencontest/README.md) open check. Each was copied into two independent runs with exactly the same 24,000 fresh frames. One kept the original four future frames per grid. The other used one per grid, expanding only future time positions as in vm-00392. All models see 24 actual frames through six grids, then jointly predict the next eight frames in a single pass. The [vm-00222](../00222-duration/README.md) visual encoder and decoder remain frozen.

The primary scores are center hits on food and ball at +8, within two pixels. Each check covers 1,024 histories per world, with 2,048 targets of each disc type, 1,005 eligible balls and 1,024 paddles. The tables compare means over 9k, 12k, 15k, 18k, 21k and 24k ticks. Changes are percentage points for one frame minus four. Misses mean the detector found no positive match. A detected object too far from the target also fails the hit test.

| Object | Hits 4 (%) | Hits 1 (%) | Change | Wins of 6 | Misses 4 (%) | Misses 1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | 22.13 | 15.36 | -6.76 | 0 | 13.79 | 12.70 |
| Poison | 31.45 | 28.39 | -3.06 | 1 | 11.34 | 10.94 |
| Ball | 24.46 | 8.67 | -15.79 | 0 | 63.20 | 86.27 |
| Paddle | 96.63 | 96.60 | -0.03 | 2 | 1.84 | 1.90 |

Neither world met the planned two-point gain with four wins and no more than two points lost on the secondary skill. The failure looks different between worlds. Food was detected a little more often with one frame but localized less accurately. On Breakout, missing the ball outright was much more common. The paddle score barely changed.

### Matched targets

Each row pairs the exact same object, history and checkpoint. The counts include the same questions at six different saves.

| Object | Fixed by one | Lost by one | Both hit | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Food | 289 | 1,120 | 1,599 | 9,280 |
| Poison | 537 | 913 | 2,952 | 7,886 |
| Ball | 170 | 1,122 | 353 | 4,385 |
| Paddle | 13 | 15 | 5,922 | 194 |

The primary losses occurred in all four open recordings. Changes within recordings, in percentage points, were

| Object | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| Food | -6.18 | -7.36 | -6.38 | -7.13 |
| Poison | -2.90 | -3.61 | -3.03 | -2.70 |
| Ball | -17.33 | -14.58 | -15.39 | -15.86 |
| Paddle | 0.07 | -0.20 | 0.00 | 0.00 |

## Can vision preserve the moving objects?

For a reconstruction control we gave the encoder the actual eight future images packed in each format and immediately decoded them. The predictor never receives those answers. These are percentages at +8.

| Object | Vision 4 | Vision 1 | Before training 4 | Before training 1 | Final 4 | Final 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | 100.00 | 100.00 | 12.35 | 2.98 | 23.00 | 15.72 |
| Poison | 100.00 | 100.00 | 8.25 | 8.11 | 31.69 | 31.93 |
| Ball | 99.80 | 87.16 | 22.39 | 0.00 | 21.19 | 5.97 |
| Paddle | 100.00 | 100.00 | 96.58 | 89.26 | 95.70 | 96.19 |

The ball was already harder to read after the one-frame visual round trip, dropping from 99.80% to 87.16%. Food survived both round trips perfectly. A visual round trip alone cannot explain the food result. The one-frame predictor also started at 0% ball accuracy after converting the position embeddings. The comparison measures adaptation from a four-frame checkpoint and cannot say how an equally trained model starting from scratch would behave.

### Forecast accuracy over time

| Ticks | Food 4 | Food 1 | Poison 4 | Poison 1 | Ball 4 | Ball 1 | Paddle 4 | Paddle 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 12.35 | 2.98 | 8.25 | 8.11 | 22.39 | 0.00 | 96.58 | 89.26 |
| 500 | 23.93 | 7.86 | 30.47 | 22.90 | 16.72 | 0.10 | 96.09 | 96.48 |
| 3,000 | 18.60 | 6.88 | 29.74 | 22.27 | 26.87 | 2.49 | 96.48 | 96.58 |
| 6,000 | 24.07 | 12.99 | 32.37 | 28.91 | 24.38 | 5.87 | 96.78 | 96.88 |
| 9,000 | 24.61 | 17.87 | 31.98 | 27.10 | 24.88 | 4.48 | 96.68 | 96.48 |
| 12,000 | 20.21 | 11.38 | 33.59 | 29.00 | 12.94 | 5.47 | 96.88 | 96.48 |
| 15,000 | 21.53 | 16.31 | 27.20 | 22.95 | 24.28 | 10.65 | 97.07 | 96.88 |
| 18,000 | 17.92 | 11.33 | 27.54 | 24.76 | 27.26 | 8.46 | 96.68 | 96.78 |
| 21,000 | 25.49 | 19.58 | 36.72 | 34.62 | 36.22 | 17.01 | 96.78 | 96.78 |
| 24,000 | 23.00 | 15.72 | 31.69 | 31.93 | 21.19 | 5.97 | 95.70 | 96.19 |

### Mean absolute error in gray levels out of 255

| World and frames/grid | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs 4 | 4.94 | 5.50 | 6.08 | 6.83 | 7.94 | 8.91 | 9.79 | 10.72 |
| Discs 1 | 4.30 | 4.82 | 5.49 | 6.28 | 7.34 | 8.32 | 9.39 | 10.49 |
| Breakout 4 | 1.29 | 1.46 | 1.44 | 1.59 | 1.42 | 1.56 | 1.52 | 1.65 |
| Breakout 1 | 1.18 | 1.19 | 1.21 | 1.24 | 1.26 | 1.28 | 1.29 | 1.32 |

The one-frame predictions had lower mean pixel error at **every horizon in both worlds**. A small object has few pixels compared with the background. A predictor can improve this average while losing the object.

## Training and cost

Both arms used seed 409 and the original motion generators, including disc renewal. No visit needed replacement to exclude the open histories. Each 2,000-tick visit gives 1,969 sliding 24+8 updates after the first 31 ticks. Each model got 23,628 updates with fresh AdamW at 0.00003, no weight decay, no replay, routing or extra refinement. The comparison uses equal ticks and changes compute.

| Frames/grid | Output grids | Total tokens | Parameters | Output KiB | Discs seconds | Breakout seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 128 | 2,699,200 | 8 | 40.81 | 40.76 |
| 1 | 8 | 224 | 2,700,352 | 32 | 76.17 | 76.01 |

Output size counts float32 future codes only. Training on the 4090 includes save time and excludes initialization and validation. Each one-frame target is repeated four times to fit the frozen visual interface. We average the repeated decoder channels before rounding. This changes the target format, positions, token count and averaging together. Both arms minimize the sum of mean squared code and pixel errors.

## Checks and limits

The archive hashes identified the original T8 and T10. We regenerated the streams, checked each 24-frame training input against open histories and verified frozen vision. For each run the first 24 updates, optimizer moments and clocks matched ordinary AdamW. The four-frame starts reproduced all 2,048 archived +8 images. The project reader and an independent implementation of its detection rule agreed on each object. Only the open histories were used. No closed exam, second seed, long-term retention or simultaneous multiworld training was tested.

From this directory with the project environments and archives for vm-00222 and vm-00391, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used CARD=1 and evaluation used EVAL_CARD=0 in PCI bus order. The Discs and Breakout folders hold the streams, snapshots, forecasts, reconstruction controls and training metadata. The summary includes counts, missed detections, matched changes and recording splits.

A clean export of `exp/vm-00394` matched the source manifest and passed 12 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep four frames per grid for motion comparisons. Before choosing a universal output format, test a change that preserves the original four-frame forecast at initialization. Measure small-object detection and location separately from pixel error.
