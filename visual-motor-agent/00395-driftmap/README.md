# vm-00395 · Does a patch winner move with the object?

**Complete · 2026-12-22.** Source `exp/vm-00395` · [Plan](../tasks/00410-driftmap.md) · [Transfer](../dev/driftmap.py) · [Audit and scores](../dev/driftmap_scores.py) · [Media](../dev/driftmap_media.py) · [Makefile](Makefile)

**Moving the choices improved letter and disc prediction over a fixed map at all six checkpoints.** Letter accuracy rose from 66.76% to 68.40%. The single predictor with the lowest error on observed frames reached 67.83% and still led on food and the Breakout ball. No primary skill met the planned two-point threshold.

[Compare the original images, motion estimates and forecasts](/home/user/data/research/visual-motor-agent/exp_00395/comparison.html). The offline viewer has 28 fixed examples per world for each checkpoint. The scores below use every open example.

[Watch the projected maps](/home/user/data/research/visual-motor-agent/exp_00395/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00395/summary.json)

![Six-check means and one Discs history with tile displacements, assignments and forecasts](images/accuracy.png)

## What moved

In [vm-00393](../00393-patchvote/README.md) each of ten frozen [vm-00391](../00391-tencontest/README.md) Transformers predicted frames 17–24 from 1–16. The best two models by whole-image squared error then forecast from all 24 frames. We reused their saved outputs. This is an offline selection experiment with frozen vision and no training.

* **Whole** uses the overall winner everywhere. **Hard** gives each 8 × 8 tile to the candidate with lower past error there.
* **Drift** compares each tile at frame 24 with patches in frame 16. It searches up to 16 pixels along each axis in two-pixel steps, requiring at least a 20% error reduction over a stationary match and positive improvement. A tie favors shorter motion, then the first match in row order.
* Project the winning model ID forward by that displacement scaled by the forecast horizon divided by eight, rounding to even at half pixels. Clip at boundaries. Overlaps favor larger absolute reductions in matching error, then earlier tiles. Uncovered pixels retain Hard. Read the chosen forecast at the destination. No image pixels are shifted.

The same rule runs on all worlds. Only past observations inform it. We score the requested horizon, +7 for exact letter identity and +8 for object detection within two pixels of the true center. A missing object is a failure. The router uses no world ID.

## Mean accuracy and decision

Percent correct across the six checkpoints. The bottom two rows give Drift's percentage point change and number of strictly better checkpoints out of six.

| Selection | Letter +7 | Food +8 | Poison +8 | Ball +8 | Paddle +8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole | 67.83 | 9.09 | 16.72 | 12.92 | 93.86 |
| Hard | 66.76 | 7.66 | 15.15 | 12.27 | 94.30 |
| Drift | 68.40 | 8.26 | 16.72 | 11.96 | 94.29 |
| Drift vs Hard | +1.64 (6/6) | +0.60 (6/6) | +1.57 (6/6) | -0.32 (1/6) | -0.02 (2/6) |
| Drift vs Whole | +0.57 (3/6) | -0.83 (1/6) | +0.01 (3/6) | -0.96 (1/6) | +0.42 (4/6) |

The plan required a gain of at least two points and wins on at least four checks for letters, food or ball. A general recommendation required the same primary skill to qualify against both references and no other primary mean to fall more than two points. **No primary skill qualified against either reference.** Differences are computed before rounding.

## Did past winners still win locally?

The geometric projection is shared across checkpoints for each history. Only part of the projected area changes model. A stationary tile and the incoming tile can already belong to the same predictor.

| World | Tiles projected % | Pixels covered % | Model changed % | Histories with any switch |
| --- | ---: | ---: | ---: | ---: |
| A | 90.20 | 52.34 | 17.02 | 5,369 / 5,376 |
| Discs | 63.55 | 41.28 | 12.56 | 6,144 / 6,144 |
| Breakout | 6.30 | 5.32 | 1.22 | 4,894 / 6,144 |

The table below asks how often each rule chose the closer of the two unrounded predictions. Win rates exclude exact squared-error ties. Mean squared errors (MSE) include ties and use intensities from 0 to 1. A pixel is **changed** if its true intensity differs from frame 24 by at least 16 gray levels out of 255. **Both** restricts changed pixels to those where Drift and Hard picked different models. Future information defines these diagnostic groups only.

| Pixels | Non-ties | Whole % | Hard % | Drift % | Whole MSE | Hard MSE | Drift MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A all | 22,020,086 | 50.64 | 52.15 | 53.08 | 0.03068 | 0.03228 | 0.03137 |
| A changed | 4,716,767 | 53.78 | 52.05 | 53.65 | 0.09804 | 0.10316 | 0.10054 |
| A both | 812,592 | 50.60 | 45.35 | 54.65 | 0.09262 | 0.10424 | 0.08906 |
| Discs all | 25,165,803 | 50.49 | 51.48 | 51.43 | 0.00984 | 0.01005 | 0.00997 |
| Discs changed | 5,659,934 | 52.53 | 48.91 | 50.33 | 0.03012 | 0.03155 | 0.03104 |
| Discs both | 982,080 | 53.17 | 45.91 | 54.09 | 0.02999 | 0.03289 | 0.02998 |
| Breakout all | 25,165,702 | 50.10 | 52.76 | 52.76 | 0.00146 | 0.00146 | 0.00145 |
| Breakout changed | 178,584 | 51.37 | 50.86 | 51.17 | 0.14560 | 0.14847 | 0.14777 |
| Breakout both | 26,258 | 50.51 | 48.96 | 51.04 | 0.12790 | 0.13447 | 0.12970 |

Where both choices and intensity changed, Drift won 54.65% of the time on letters, 54.09% on Discs and 51.04% on Breakout. Across all pixels with changed intensity, Drift lowered MSE relative to Hard in every world. Whole had the lowest MSE on that wider set in all three. Only 1.22% of all Breakout pixels changed model. A few pixels can determine whether a ball is detected, and the ball score fell.

Changing intensity includes newly revealed background and replacement glyphs. A patch can match a different letter or a different object. Even a lower pixel error cannot establish identity tracking.

## Checkpoints and paired outcomes

Each cell below lists Whole / Hard / Drift accuracy in percent.

| Ticks (k) | Letter +7 | Food +8 | Poison +8 | Ball +8 | Paddle +8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 850 | 41.45 / 40.11 / 43.80 | 6.98 / 6.54 / 6.84 | 12.11 / 11.47 / 13.53 | 5.67 / 6.37 / 5.47 | 90.82 / 91.31 / 91.89 |
| 880 | 58.22 / 61.52 / 64.01 | 6.35 / 6.98 / 7.13 | 15.72 / 13.28 / 15.23 | 5.47 / 5.77 / 5.67 | 94.63 / 94.34 / 94.34 |
| 910 | 80.02 / 77.08 / 77.70 | 14.26 / 10.84 / 12.16 | 28.17 / 23.05 / 25.05 | 12.54 / 12.54 / 12.34 | 93.55 / 93.95 / 93.95 |
| 940 | 77.45 / 74.60 / 75.09 | 9.03 / 7.32 / 8.54 | 19.58 / 18.95 / 20.85 | 19.20 / 18.91 / 18.21 | 95.02 / 95.70 / 95.90 |
| 970 | 74.77 / 71.63 / 73.45 | 9.38 / 6.93 / 7.52 | 14.16 / 12.60 / 13.92 | 15.52 / 14.23 / 13.83 | 95.31 / 95.70 / 95.21 |
| 1000 | 75.08 / 75.62 / 76.37 | 8.54 / 7.32 / 7.37 | 10.55 / 11.57 / 11.77 | 19.10 / 15.82 / 16.22 | 93.85 / 94.82 / 94.43 |

For each reference, a gain is one target Drift alone got right and a loss is one target only that reference got right. Across six checks there were 86,016 scored letter cells, 12,288 food and 12,288 poison instances, 6,030 eligible balls and 6,144 paddles.

| Gained / lost | Letter +7 | Food +8 | Poison +8 | Ball +8 | Paddle +8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six checks vs Hard | 2,745 / 1,333 | 295 / 221 | 512 / 319 | 46 / 65 | 24 / 25 |
| Six checks vs Whole | 4,063 / 3,572 | 385 / 487 | 654 / 653 | 183 / 241 | 87 / 61 |
| 1M vs Hard | 275 / 168 | 47 / 46 | 56 / 52 | 17 / 13 | 0 / 4 |
| 1M vs Whole | 529 / 344 | 65 / 89 | 102 / 77 | 47 / 76 | 16 / 10 |

These missed detections exclude objects that were detected too far away.

| Missing across six | Food +8 | Poison +8 | Ball +8 | Paddle +8 |
| --- | ---: | ---: | ---: | ---: |
| Whole | 5,865 | 5,115 | 4,692 | 122 |
| Hard | 6,525 | 5,115 | 4,708 | 130 |
| Drift | 6,386 | 5,076 | 4,748 | 129 |

### Recording variation

Mean difference in percentage points for each primary skill within each open recording.

| Drift change | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| A vs Hard | +1.65 | +1.53 | +1.86 | +1.53 |
| food vs Hard | +1.01 | +0.42 | +0.39 | +0.59 |
| ball vs Hard | -0.46 | +0.13 | -0.60 | -0.33 |
| A vs Whole | +0.72 | +0.31 | +1.13 | +0.13 |
| food vs Whole | -0.52 | -0.78 | -0.81 | -1.20 |
| ball vs Whole | -2.19 | -0.52 | -0.87 | -0.27 |

The small letter gain against Whole appeared in all four recordings. Food and ball trailed Whole in all four. These are repeated questions from one training trajectory. They cannot establish reproducibility across seeds, continual retention, specialization or a benefit from training a motion model.

## Verification and reproduction

We authenticated the archived vm-00393 manifest, summary and 18 forecast files. The audit reconstructed the open histories and every pair and local assignment. It recomputed all block matches by integer subtraction, all overlaps by independent pixel placement and each rounded forecast from the saved pair. It reproduced per-recording reference counts and cross-checked each scored target count against the original readers. Synthetic tests cover displacement, the acceptance boundary, clipping, collisions, ties and source integrity. The closed exam remained sealed.

From this directory with the project environments and archives for vm-00393, run

```sh
export OUT="$(mktemp -d)"
make test run
```

The CPU run reads the original archive via MAPS. The pred directory contains observed frames 16 and 24, estimated steps, match improvements, tile owners, the three predictions and open scoring targets. The summary records scores, paired changes and pixel diagnostics at each checkpoint. The examples match the fixed indices from vm-00393 and were chosen independently of scores.

A clean export of `exp/vm-00395` matched the source manifest and passed 7 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep Whole as the baseline. A useful control would shuffle accepted motion vectors among moving tiles within each history. That would test whether the measured gains require matching the direction of motion or simply replacing some fixed choices.
