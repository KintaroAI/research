# vm-00393 · Can two Transformers divide a forecast by region?

**Complete · 2026-12-22.** Source `exp/vm-00393` · [Plan](../tasks/00408-patchvote.md) · [Forecasts](../dev/patchvote.py) · [Scores](../dev/patchvote_scores.py) · [Checks](../dev/patchvote_check.py) · [Media](../dev/patchvote_media.py) · [Makefile](Makefile)

**The two models shared almost every image, but the spatial map did not improve prediction reliably.** Giving each 8 × 8 patch to the more accurate of two models reduced mean letter accuracy from 67.83% to 66.76%. Blending them locally reached 69.58%, below the 70.12% from one weight for the whole picture. Both blends lost more than four percentage points on the Breakout ball.

[Inspect the patch maps and forecasts](/home/user/data/research/visual-motor-agent/exp_00393/comparison.html) for 28 fixed examples per world at each checkpoint. The scores use all open examples.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00393/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00393/summary.json)

![Six-checkpoint scores and examples showing which Transformer supplied each patch](images/accuracy.png)

## What the map knows

Could one predictor draw a moving object while another supplies the background? We tried to infer each model's useful regions from a short test on the recent past. We used all ten original [vm-00391](../00391-tencontest/README.md) Transformers with frozen [vm-00222](../00222-duration/README.md) vision. Each model still uses four frames per grid. The [vm-00392](../00392-cliptime/README.md) changes are separate.

1. For each 24-frame history, each of the ten models sees frames 1–16 and predicts 17–24. Compare those predictions with the eight frames already observed. Average squared pixel error over time and either the whole image or each of 64 patches.
2. Select the two models with the lowest whole-image errors for this history. Use the patch errors to assign a model or a blend to each region.
3. Predict the next eight frames from all 24 observations. Apply the same assignments to each of the eight future frames. The only information used to assign regions is past error. No world label or future answer enters selection.

The pair is chosen afresh for each question. This measures how well we can read out a frozen bank. The live competition kept its pair between turns and periodically tried a challenger. There was no further training, replay or closed exam here.

| Method | How a forecast is made |
| --- | --- |
| Whole | Use the global winner everywhere. This is the original Auto diagnostic. |
| Mean | Give both models equal weight everywhere. |
| Global | Blend the pair using their inverse whole-image errors. |
| Hard | Choose the lower-error model of the pair at each 8 × 8 pixel patch. |
| Soft | Blend the pair by inverse error within each 8 × 8 patch. |
| Coarse | Compare errors on 16 × 16 pixel tiles, then pick a winner in each. |
| Latent | Use the Coarse map to choose each vector on both 4 × 4 future grids before decoding. |
| All | Let any of the ten models win each 8 × 8 patch. |

Pixel blends precede rounding. Both inverse rules add 0.000001 to squared error on a 0–1 brightness scale before inversion and normalize the two weights to sum to one. Local ties favor the better global model in a pair. Whole-image and ten-way ties favor the lower ID. The All rule can require up to ten future forecasts, one per model that wins a patch. For this comparison we computed all ten for every history, so the component forecasts could also be verified.

## Mean accuracy

A uses exact glyphs seven ticks ahead. On Discs and Breakout, a hit requires detecting the object within two pixels of its true center eight ticks ahead. Each checkpoint uses 896 boards with 16 letters each (128 boards at seven ages), 2,048 targets of each disc type, 1,005 eligible balls and 1,024 paddles. We average percentages over the same questions at six saves from one run, all following Breakout.

| Method | Letters | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole | 67.83 | 9.09 | 16.72 | 12.92 | 93.86 |
| Mean | 69.63 | 8.06 | 14.30 | 7.30 | 94.84 |
| Global | 70.12 | 8.19 | 14.93 | 7.91 | 95.04 |
| Hard | 66.76 | 7.66 | 15.15 | 12.27 | 94.30 |
| Soft | 69.58 | 8.08 | 14.99 | 8.29 | 95.00 |
| Coarse | 65.90 | 8.06 | 16.14 | 12.29 | 94.25 |
| Latent | 66.00 | 8.04 | 15.93 | 11.81 | 94.38 |
| All | 50.30 | 2.12 | 9.74 | 1.96 | 76.24 |

The plan required a mean gain of at least two percentage points over Whole and a win at four or more checks on letters, food or ball. A general recommendation also required losses of at most two points on the other two. The columns below give point differences and numbers of wins out of six.

| Against Whole | Letters | Food | Ball |
| --- | ---: | ---: | ---: |
| Mean | +1.80 (4/6) | -1.03 (1/6) | -5.62 (0/6) |
| Global | +2.29 (4/6) | -0.90 (1/6) | -5.01 (0/6) |
| Hard | -1.07 (2/6) | -1.43 (1/6) | -0.65 (2/6) |
| Soft | +1.75 (4/6) | -1.01 (2/6) | -4.63 (0/6) |
| Coarse | -1.93 (2/6) | -1.03 (1/6) | -0.63 (1/6) |
| Latent | -1.83 (2/6) | -1.05 (2/6) | -1.11 (1/6) |
| All | -17.53 (0/6) | -6.97 (0/6) | -10.96 (0/6) |

Only Global met the single-skill threshold, on letters. It lost 5.01 points on the ball and so failed the general test. No spatial method cleared even the single-skill threshold. The paddle, already near 94%, improved a little under most methods. Giving all ten models local control produced the lowest average in every column.

### Does the location itself help?

| Difference in points (wins) | Letters | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Soft minus Global | -0.53 (1/6) | -0.11 (2/6) | +0.06 (4/6) | +0.38 (5/6) | -0.03 (3/6) |
| Latent minus Coarse | +0.10 (4/6) | -0.02 (3/6) | -0.20 (1/6) | -0.48 (0/6) | +0.13 (5/6) |

Soft uses the same two models and weighting formula as Global. Switching to patch errors lost 0.53 points on letters and recovered 0.38 points on the ball. Mixing vectors before decoding instead of taking the corresponding decoded tiles changed each average by less than half a point. The decoder can spread one vector's influence across tile boundaries.

### How much of the image changed hands?

The first three columns give the runner-up's mean percentage of pixels, blend weight or code sites. The last three give the percentage of histories where both global leaders contributed.

| Method | A | Discs | Breakout | Both A | Both Discs | Both Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Mean | 50.00 | 50.00 | 50.00 | 100.00 | 100.00 | 100.00 |
| Global | 38.73 | 47.25 | 45.63 | 100.00 | 100.00 | 100.00 |
| Hard | 33.33 | 45.39 | 47.84 | 99.87 | 100.00 | 99.97 |
| Soft | 41.81 | 48.69 | 49.17 | 100.00 | 100.00 | 100.00 |
| Coarse | 29.98 | 40.84 | 44.75 | 95.76 | 99.69 | 97.36 |
| Latent | 29.98 | 40.84 | 44.75 | 95.76 | 99.69 | 97.36 |
| All | 24.17 | 19.76 | 24.49 | 99.81 | 99.95 | 98.01 |

For Hard, the second model supplied one third of the letter image and almost half of each motion image. Both models contributed on 5,369 of 5,376 letter histories across checks. All assigned 24.29% of letter patches, 52.40% of Discs patches and 48.71% of Breakout patches to models outside the global pair. Frequent sharing alone says little about whether the chosen regions make a coherent future.


## Checkpoints and paired outcomes

The last checkpoint alone can give a different impression. Hard edged past Whole on letters there, while losing on average.

| Letters | 850k | 880k | 910k | 940k | 970k | 1000k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole | 41.45 | 58.22 | 80.02 | 77.45 | 74.77 | 75.08 |
| Mean | 45.36 | 66.16 | 76.93 | 74.29 | 76.87 | 78.19 |
| Global | 45.58 | 65.61 | 79.28 | 75.57 | 77.16 | 77.50 |
| Hard | 40.11 | 61.52 | 77.08 | 74.60 | 71.63 | 75.62 |
| Soft | 44.45 | 65.46 | 78.61 | 75.23 | 76.14 | 77.62 |
| Coarse | 38.50 | 59.88 | 76.79 | 74.80 | 70.30 | 75.13 |
| Latent | 38.89 | 59.86 | 76.86 | 74.80 | 70.44 | 75.17 |
| All | 23.05 | 40.68 | 68.65 | 59.54 | 53.17 | 56.72 |

| Ball | 850k | 880k | 910k | 940k | 970k | 1000k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole | 5.67 | 5.47 | 12.54 | 19.20 | 15.52 | 19.10 |
| Mean | 2.79 | 3.18 | 7.36 | 14.73 | 7.16 | 8.56 |
| Global | 2.89 | 3.28 | 8.26 | 14.73 | 7.96 | 10.35 |
| Hard | 6.37 | 5.77 | 12.54 | 18.91 | 14.23 | 15.82 |
| Soft | 3.78 | 3.38 | 9.05 | 15.72 | 8.26 | 9.55 |
| Coarse | 5.07 | 5.37 | 13.13 | 19.10 | 13.73 | 17.31 |
| Latent | 4.78 | 5.37 | 12.84 | 18.51 | 13.43 | 15.92 |
| All | 2.59 | 1.00 | 1.29 | 2.89 | 2.09 | 1.89 |


At **one million ticks** we paired each target with the identical target under Whole. Each cell lists newly correct targets followed by previously correct targets lost. These are counts.

| Fixed / lost | Letters | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean | 719 / 272 | 76 / 84 | 83 / 83 | 15 / 121 | 24 / 11 |
| Global | 562 / 214 | 74 / 82 | 82 / 79 | 13 / 101 | 22 / 6 |
| Hard | 429 / 351 | 69 / 94 | 104 / 83 | 52 / 85 | 19 / 9 |
| Soft | 610 / 246 | 67 / 82 | 91 / 79 | 21 / 117 | 23 / 5 |
| Coarse | 342 / 334 | 59 / 88 | 82 / 74 | 45 / 63 | 17 / 6 |
| Latent | 376 / 362 | 61 / 97 | 93 / 79 | 44 / 76 | 18 / 6 |
| All | 336 / 2,968 | 31 / 152 | 94 / 138 | 8 / 181 | 18 / 157 |

### When the detector found nothing

These are absent detections summed across all six saves. A detection too far away is also incorrect but is excluded from this table.

| Method | Food / 12,288 | Poison / 12,288 | Ball / 6,030 | Paddle / 6,144 |
| --- | ---: | ---: | ---: | ---: |
| Whole | 5,865 | 5,115 | 4,692 | 122 |
| Mean | 7,318 | 6,679 | 5,269 | 121 |
| Global | 7,179 | 6,508 | 5,220 | 120 |
| Hard | 6,525 | 5,115 | 4,708 | 130 |
| Soft | 7,186 | 6,251 | 5,160 | 121 |
| Coarse | 6,266 | 5,043 | 4,712 | 129 |
| Latent | 6,265 | 5,072 | 4,745 | 129 |
| All | 7,290 | 4,027 | 5,313 | 994 |

Global missed the ball 528 more times than Whole. A blend of two displaced predictions can make a small bright object harder to detect. The count is consistent with that explanation, though the cause was not measured.

### Variation across recordings

Mean percentage point differences within each of the four open recordings show where the direction changes.

| Comparison | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| Global minus Whole, letters | +2.74 | +2.09 | +2.62 | +1.70 |
| Global minus Whole, ball | -5.58 | -4.69 | -5.42 | -4.35 |
| Hard minus Whole, ball | -1.73 | -0.65 | -0.27 | +0.07 |
| Soft minus Global, letters | -0.48 | -0.51 | -0.66 | -0.48 |
| Soft minus Global, ball | +0.27 | +0.52 | +0.27 | +0.47 |
| Latent minus Coarse, letters | -0.01 | +0.13 | +0.09 | +0.20 |

The slight ball loss with Hard varied in direction. Global's letter gain and ball cost appeared in all four recordings. Soft lost on letters against Global in all four. The recordings reuse the same models and cannot replace independent training runs.

## Limits and verification

A map estimates which predictor was accurate at a fixed location in the past. The object may move to a different patch. Background can dominate squared error, and the 16-frame selection test has less context than the 24-frame forecast. Our test cannot distinguish those explanations. It does not evaluate a learned map, motion tracking, local training, live switching or long-term retention.

We verified input hashes, history boundaries, model IDs, suffix errors and every single-model image at the scored horizons against vm-00391. Whole reproduced the original Auto counts and scores. We independently recomputed the ten candidate forecasts and local errors, reconstructed selections and blends, decoded the mixed codes again and checked the target counts against the project readers. Tests include patch geometry, ties and the scoring rules.

From this directory with the project environments and archives for vm-00222 and vm-00391, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 EVAL_CARD=0
```

We used GPU 0 (3090) in PCI bus order. The pred directory holds the 18 checkpoint and world files with the observed errors, maps, chosen pairs, future codes and scored images. The summary includes recording splits, usage and paired counts for every save. The interactive page and video use examples chosen by index independently of the scores.

A clean export of `exp/vm-00393` matched the source manifest and passed 19 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep Whole as the reference. Before changing how the models train, test whether recent local wins predict future local wins on moving regions. Compare maps tied to fixed coordinates with maps carried along by motion estimated from observed frames. Use the same two candidates and keep future truth for scoring only.
