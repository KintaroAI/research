# vm-00399 · Do competitive updates preserve skills when worlds alternate?

**Complete · 2026-12-22.** Source `exp/vm-00399` · [Plan](../tasks/00414-tilelife.md) · [Training](../dev/tilelife.py) · [Forecasts](../dev/tilelife_eval.py) · [Scores](../dev/tilelife_scores.py) · [Media](../dev/tilelife_media.py) · [Makefile](Makefile)

**Competition raised ball accuracy after a switch, but neither world passed the retention test.** Across the last six complete gaps, ball accuracy after a 2,000-tick Discs visit averaged 22.70% with the 75/25 pair and 20.20% with Uniform using the patch selector. The competitive pair was already 1.26 points ahead before the switch. Both pairs actually improved on average while away. Food accuracy after Breakout differed by 0.42 points.

[Step through all 24 visits](/home/user/data/research/visual-motor-agent/exp_00399/comparison.html) to see each forecast, which predictor supplied each region, and the two worlds at the same checkpoint.

[Watch both worlds across switches](/home/user/data/research/visual-motor-agent/exp_00399/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00399/summary.json)

![Accuracy of food and ball forecasts after each of 24 visits](images/accuracy.png)

## A direct forgetting test

Each condition has one pair of Transformers that learns in order from 2,000 ticks of Discs, then 2,000 ticks of Breakout, repeating twelve times. Both models keep their weights and AdamW moments across every switch. Both conditions start from the same T8 and T10 pair at one million ticks in [vm-00391](../00391-tencontest/README.md). The two training rules come from [vm-00396](../00396-patchlearn/README.md).

* **Uniform** trains both models on their own full images and codes.
* **Local** gives a model three times as much weight on an 8 × 8 tile it predicted better than its competitor as on a tile it lost. Ties split evenly. Each model's weights average one. Tile errors are measured across eight frames after the training target arrives. We pool 2 × 2 tiles for the code loss. The choice receives no gradients.

We tested both worlds at initialization and after every visit. Each check uses 1,024 open histories per world. An object must be detected within two pixels of its true position eight ticks ahead. There are 2,048 eligible targets per disc type, 1,005 balls and 1,024 paddles. Both models predict observed frames 17–24 from the first 16. **Hard** chooses the lower-error predictor per patch and **Whole** chooses one for the image. Both make fresh forecasts using all 24 observations. Patch ties use Whole, global ties use T8. There is no world label or answer in the selection rule.

### How much of a skill remains?

**Own** is accuracy immediately after training in that world. **After** measures those same targets after 2,000 ticks in the other world. **Loss** is Own minus After in percentage points. A negative loss means improvement. We average the last six complete gaps per world for the planned comparison. Discs gaps start at 26k through 46k and Breakout gaps at 24k through 44k, every 4k. The first Discs visit precedes any Breakout training in this life, and the last Breakout visit has no following visit. The full record has 12 complete Discs gaps and 11 Breakout gaps.

| Object | Own uniform | After uniform | Loss uniform | Own local | After local | Loss local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | 20.03 | 20.97 | -0.94 | 20.54 | 21.39 | -0.85 |
| Poison | 31.18 | 31.61 | -0.43 | 31.07 | 31.16 | -0.09 |
| Ball | 19.88 | 20.20 | -0.32 | 21.14 | 22.70 | -1.56 |
| Paddle | 96.78 | 96.92 | -0.15 | 96.70 | 96.73 | -0.03 |

The next table shows Local minus Uniform for accuracy. A positive reduction means Local lost less during the other visit. Wins count gaps with strictly smaller loss.

| Object | Own change | After change | Reduction | Wins of 6 |
| --- | ---: | ---: | ---: | ---: |
| Food | 0.51 | 0.42 | -0.09 | 2 |
| Poison | -0.11 | -0.45 | -0.34 | 3 |
| Ball | 1.26 | 2.50 | 1.24 | 5 |
| Paddle | -0.08 | -0.20 | -0.11 | 2 |

The plan required at least two points less Hard forgetting on the primary skill, at least four wins, at most two points lower Own and a higher After. Both worlds must pass for a general retention claim. A second test asks if After improves by at least two points even if forgetting does not.

**Neither world passed.** Ball accuracy improved during Discs by 1.56 points with Local and 0.32 with Uniform. The extra 1.24 points favored Local in five gaps out of six, below the two-point requirement. Its absolute After advantage of 2.50 points did clear the separate bar, with higher scores on all six checks. Food gained slightly more under Uniform during Breakout. Neither task showed sustained average forgetting over these late gaps.

Large losses still occur. For example, from 30k to 32k, during a Breakout visit, Local ball accuracy fell from 22.39% to 8.96%. A low score at a switch can originate during training on that same skill. The final scores alone would miss this volatility.

### Acquisition and peaks

These columns show initial, peak and final Hard accuracy, and the mean point gain during each visit to that world. Acquisition includes all twelve own visits and a separate mean for the last six. The last six Breakout acquisition visits end at 28k through 48k. Final scores follow Breakout, so Discs has just spent one visit away.

| Object | Training | Start | Peak | Peak tick | Final | Gain all | Gain late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | Uniform | 8.98 | 23.68 | 30,000 | 21.78 | 0.88 | -0.25 |
| Food | Local | 8.98 | 25.15 | 30,000 | 21.29 | 0.93 | -0.20 |
| Poison | Uniform | 6.35 | 33.79 | 10,000 | 32.96 | 2.99 | 0.06 |
| Poison | Local | 6.35 | 34.42 | 10,000 | 33.11 | 3.04 | 0.34 |
| Ball | Uniform | 19.30 | 27.36 | 44,000 | 19.90 | -1.29 | 0.28 |
| Ball | Local | 19.30 | 30.55 | 38,000 | 21.09 | -1.97 | -1.36 |
| Paddle | Uniform | 96.58 | 97.17 | 46,000 | 95.80 | -0.15 | -0.31 |
| Paddle | Local | 96.58 | 97.07 | 24,000 | 95.51 | -0.11 | -0.29 |

### Complete time course

Both primary scores are measured after the visit named on the row.

| Tick | Visit ended | Food uniform | Food local | Ball uniform | Ball local |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Start | 8.98 | 8.98 | 19.30 | 19.30 |
| 2,000 | Discs | 19.24 | 20.26 | 23.38 | 23.28 |
| 4,000 | Breakout | 17.14 | 17.87 | 22.99 | 25.07 |
| 6,000 | Discs | 19.63 | 20.70 | 23.08 | 26.37 |
| 8,000 | Breakout | 17.33 | 18.65 | 10.25 | 12.84 |
| 10,000 | Discs | 21.48 | 21.09 | 13.13 | 14.83 |
| 12,000 | Breakout | 19.48 | 20.41 | 18.31 | 19.70 |
| 14,000 | Discs | 16.99 | 19.14 | 20.40 | 20.40 |
| 16,000 | Breakout | 19.24 | 19.78 | 12.54 | 15.42 |
| 18,000 | Discs | 16.31 | 16.16 | 16.82 | 21.39 |
| 20,000 | Breakout | 15.09 | 15.97 | 15.32 | 17.01 |
| 22,000 | Discs | 15.72 | 16.65 | 16.12 | 19.20 |
| 24,000 | Breakout | 17.63 | 17.38 | 16.32 | 19.90 |
| 26,000 | Discs | 20.90 | 21.34 | 17.61 | 22.09 |
| 28,000 | Breakout | 20.07 | 19.92 | 19.80 | 22.99 |
| 30,000 | Discs | 23.68 | 25.15 | 19.40 | 22.39 |
| 32,000 | Breakout | 21.58 | 24.02 | 8.76 | 8.96 |
| 34,000 | Discs | 16.21 | 16.60 | 10.25 | 12.14 |
| 36,000 | Breakout | 18.85 | 18.75 | 22.99 | 25.67 |
| 38,000 | Discs | 17.87 | 18.26 | 26.57 | 30.55 |
| 40,000 | Breakout | 21.34 | 21.88 | 24.08 | 21.69 |
| 42,000 | Discs | 21.53 | 22.17 | 21.09 | 22.29 |
| 44,000 | Breakout | 22.22 | 22.51 | 27.36 | 27.66 |
| 46,000 | Discs | 19.97 | 19.73 | 26.27 | 26.77 |
| 48,000 | Breakout | 21.78 | 21.29 | 19.90 | 21.09 |

### All complete gaps

Here every complete gap contributes, including the first visits.

| Object | Training | Own | After | Loss |
| --- | ---: | ---: | ---: | ---: |
| Food | Uniform | 19.13 | 19.31 | -0.18 |
| Food | Local | 19.77 | 19.87 | -0.10 |
| Poison | Uniform | 31.54 | 30.77 | 0.77 |
| Poison | Local | 31.38 | 30.57 | 0.81 |
| Ball | Uniform | 18.06 | 19.16 | -1.09 |
| Ball | Local | 19.72 | 21.67 | -1.95 |
| Paddle | Uniform | 96.72 | 96.80 | -0.08 |
| Paddle | Local | 96.66 | 96.68 | -0.02 |

## Did the models forget or did the selector change?

Each individual predictor is scored on its own as well. The table uses the same six complete late gaps for all methods. A selector can hide or amplify changes in the individual models.

| Object | Method | Own uniform | After uniform | Loss uniform | Own local | After local | Loss local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | T8 | 21.39 | 22.40 | -1.00 | 21.54 | 22.63 | -1.09 |
| Food | T10 | 16.60 | 16.83 | -0.23 | 17.39 | 17.80 | -0.41 |
| Food | Whole | 20.04 | 20.85 | -0.81 | 20.43 | 21.16 | -0.73 |
| Food | Hard | 20.03 | 20.97 | -0.94 | 20.54 | 21.39 | -0.85 |
| Ball | T8 | 19.15 | 19.29 | -0.13 | 20.43 | 21.44 | -1.01 |
| Ball | T10 | 20.93 | 23.10 | -2.17 | 22.47 | 24.86 | -2.39 |
| Ball | Whole | 20.56 | 21.86 | -1.29 | 22.09 | 24.18 | -2.09 |
| Ball | Hard | 19.88 | 20.20 | -0.32 | 21.14 | 22.70 | -1.56 |

T10 alone gave the strongest late ball accuracy of these readouts under Local, both immediately after Breakout and after Discs. T8 alone led on food. Their identities are useful diagnostics here. Selecting T10 or T8 by world would require knowledge the deployed selector does not get.

### Paired outcomes

For each training rule we track the same objects from Own to After under Hard. Counts span six late gaps, including repeated questions. Lost means an earlier hit became incorrect. Gained means a previously incorrect object became correct. Missing percentages exclude objects detected in the wrong place.

| Object | Training | Both hit | Lost | Gained | Both wrong | Missing own % | Missing after % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | Uniform | 1,893 | 568 | 684 | 9,143 | 16.46 | 18.80 |
| Food | Local | 1,925 | 599 | 704 | 9,060 | 15.03 | 16.59 |
| Poison | Uniform | 3,103 | 728 | 781 | 7,676 | 12.56 | 15.03 |
| Poison | Local | 3,049 | 769 | 780 | 7,690 | 11.78 | 13.68 |
| Ball | Uniform | 852 | 347 | 366 | 4,465 | 68.97 | 69.15 |
| Ball | Local | 921 | 354 | 448 | 4,307 | 66.67 | 65.82 |
| Paddle | Uniform | 5,933 | 13 | 22 | 176 | 1.71 | 1.81 |
| Paddle | Local | 5,922 | 19 | 21 | 182 | 1.69 | 1.87 |

### Differences by recording

Each cell is the mean Local reduction in Hard forgetting, in points.

| Object | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| Food | 0.52 | 0.26 | -1.50 | 0.36 |
| Poison | 0.03 | -0.52 | 0.33 | -1.20 |
| Ball | 1.53 | 1.50 | 0.47 | 1.47 |
| Paddle | 0.13 | -0.46 | -0.33 | 0.20 |

### Assignment shares

Train is the percentage of training tiles T10 won during all visits to the named world. Whole and Hard show the percentage of images and tiles assigned to T10. Both gives the percentage of histories with both models contributing under Hard. Own and After use the same six late gaps as above.

| World | Training | Train | Whole own | Whole after | Hard own | Hard after | Both own | Both after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | Uniform | 44.39 | 34.94 | 33.98 | 43.33 | 42.71 | 100.00 | 100.00 |
| Discs | Local | 47.63 | 43.80 | 41.10 | 47.26 | 46.06 | 100.00 | 100.00 |
| Breakout | Uniform | 50.93 | 48.63 | 50.21 | 55.87 | 52.67 | 100.00 | 100.00 |
| Breakout | Local | 51.20 | 50.80 | 52.88 | 57.81 | 53.25 | 100.00 | 100.00 |

## Training and verification

Both conditions saw the same two sets of seed 409 visits from vm-00396, interleaved in the original order within each world. Both use the frozen [vm-00222](../00222-duration/README.md) visual model, four frames per grid and eight joint forecasts. Each visit supplies 1,969 sliding 24+8 windows after 31 opening ticks without an update. Each predictor received 47,256 updates with a fresh optimizer at the start of the life, learning rate 0.00003 and no weight decay. There was no training replay. The reset boundaries are known to the window builder.

We verified the frame hashes, interleaving, optimizer clocks, starting images and observed errors against the archived parent, plus the first twelve updates and moments against conventional AdamW. Each saved pair was used for both worlds. We reconstructed the map and output choices and checked the detector results for each target. The paired scores also satisfy a consistency check. The Local advantage After minus its advantage Own must equal the reduction in forgetting.

These are correlated measurements from one starting pair, one world order and one gap length. Both models already had experience with both worlds. The probes start from histories within a single world, so they measure retention separately from the first moments of recognizing a switch. The closed exam stayed sealed.

From this directory with the project environments and archives for vm-00222 and vm-00391, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 EVAL_CARD=0
```

Training and evaluation used the 3090 in PCI bus order. The evaluation and scoring jobs read completed saves during training. The Makefile also works sequentially. The Uniform and Local folders contain weights, final moments and training logs. The two world folders hold forecasts and selection maps.

A clean export of `exp/vm-00399` matched the source manifest and passed 9 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the existing saved predictions to test whether averaging observed errors over neighboring tiles improves the selector. Compare with Whole and both individual models before changing training. A retention claim needs a condition where uniform training reliably loses skill while away.
