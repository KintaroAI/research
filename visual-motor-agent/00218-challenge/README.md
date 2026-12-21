# vm-00218 · When do the same Transformers keep winning?

**Complete · 2026-12-20.** Source `exp/vm-00218` · [Plan](../tasks/00233-challenge.md) · [Follow-up reading](../tasks/00233-memory.md) · [Model](../dev/challenge_bank.py) · [Scoring](../dev/challenge_eval.py) · [Tables](../dev/challenge_tables.py) · [Memory](../dev/challenge_memory.py) · [Makefile](Makefile)

**Replacing the best or the worst by prediction error showed no advantage over random replacement at the same times.** Over 395k–420k, Warm reached 15.16% on unseen +16 forecasts and Warm random reached 15.37%. Cold reached 0.35% against 0.56% for Cold random. The warm advantage over starting from scratch was much larger than the differences between replacement rules.

In each 20-Transformer bank, three models predict and learn. A fourth predicts without learning. It takes the best incumbent’s place if it beats all three, or the worst one's place if it loses to all three. Otherwise the trio stays. The random controls replace a uniformly sampled incumbent at exactly the same times. All times below count new simulation ticks.

**Warm** starts from the pretrained [Clock bank at 60k](../00217-clock/README.md). **Cold** starts with independently initialized predictors. They share the same frozen image encoder and decoder within a seed. **Dense** is the frozen original predictor. Accuracy is the percentage of sufficiently visible squares correctly located with the right shade in unseen combinations, 16 frames ahead. The main comparison averages the two seeds and six saves per period. The decision rule applies to each seed separately.

| Period | Warm | Warm random | Cold | Cold random | Dense |
|---|---:|---:|---:|---:|---:|
| 35k–60k | 12.81 | 12.89 | 0.07 | 0.30 | 15.80 |
| 395k–420k | 15.16 | 15.37 | 0.35 | 0.56 | 15.80 |

**420k** · [Selection in action](/home/user/data/research/visual-motor-agent/exp_00218/videos/activity_420000.mp4) · [Forecast comparison](/home/user/data/research/visual-motor-agent/exp_00218/videos/forecast_420000.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00218/summary_420000.json) · [Individual predictors](/home/user/data/research/visual-motor-agent/exp_00218/memory_420000.json)

**60k** · [Selection in action](/home/user/data/research/visual-motor-agent/exp_00218/videos/activity_60000.mp4) · [Forecast comparison](/home/user/data/research/visual-motor-agent/exp_00218/videos/forecast_60000.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00218/summary_60000.json) · [Individual predictors](/home/user/data/research/visual-motor-agent/exp_00218/memory_60000.json)

## Who keeps a seat, and who wins?

![Active time and wins by predictor](images/activity_420000.png)

A stable member took at least 95% of all eligible updates in two consecutive 5k bins. A dominant winner had the lowest pre-swap error among the three incumbents in at least 90% of contests in each of two consecutive bins. Ties go to the lower ID. Onset is the start of the first qualifying bin. Confirmation comes 10k later. End shares are from the last 5k. A reversal counts the first below-threshold bin after a qualifying spell.

| Active | Onset | Confirmed | First IDs | Reversals | Still qualifying | Peak at end (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Warm | — | — | — | 0 | — | 26.72 |
| 1 · Warm random | — | — | — | 0 | — | 28.87 |
| 1 · Cold | 35k | 45k | 10, 14 | 5 | — | 57.29 |
| 1 · Cold random | — | — | — | 0 | — | 30.34 |
| 2 · Warm | — | — | — | 0 | — | 36.61 |
| 2 · Warm random | — | — | — | 0 | — | 33.86 |
| 2 · Cold | 25k | 35k | 13, 19 | 4 | — | 71.60 |
| 2 · Cold random | — | — | — | 0 | — | 27.97 |

| Winner | Onset | Confirmed | First IDs | Reversals | Still qualifying | Peak at end (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Warm | — | — | — | 0 | — | 9.67 |
| 1 · Warm random | — | — | — | 0 | — | 10.00 |
| 1 · Cold | 35k | 45k | 14 | 1 | — | 57.00 |
| 1 · Cold random | — | — | — | 0 | — | 10.67 |
| 2 · Warm | — | — | — | 0 | — | 14.00 |
| 2 · Warm random | — | — | — | 0 | — | 12.33 |
| 2 · Cold | — | — | — | 0 | — | 65.33 |
| 2 · Cold random | — | — | — | 0 | — | 11.33 |

Both independently initialized banks switched frequently at first, then developed a stable pair inside the trio. During the first 5k ticks all 20 Transformers received updates in each cold run. The cold runs admitted an outsider in 164 and 156 of the first 299 contests. Their matched random controls had exactly the same number of swaps.

We called a predictor stable if it was active for at least 95% of updates in each of two consecutive 5k bins. Seed 1's first qualifying pair, IDs 10 and 14, started at 35k, confirmed at 45k. Seed 2's pair, IDs 13 and 19, started at 25k, confirmed at 35k. In the 55k–60k interval the two IDs were always active in each seed. Through 60k neither warm run nor any of the four random controls met the stability test.

Winning is different from staying active. In seed 1, ID 14 won 1,048 consecutive contests by having the lowest error among the three incumbents. It won 77.67% in the 55k–60k interval. In seed 2 the 55k–60k interval wins split 53.67% and 46.33% between IDs 19 and 13. The first seed met the separate 90% dominance criterion and later fell below it. The second had not met that criterion by 60k. The initial cold tie had selected IDs 0, 1, 19 in both seeds.

Neither cold pair held its seats permanently. By 420k no model qualified as a stable incumbent or dominant winner in any run. Even in the final 5k, the busiest Cold member still took 57.29% and 71.60% of eligible updates across the two seeds. With Warm these shares were 26.72% and 36.61%. The streak of 1,048 consecutive wins remained the longest in the experiment.

### How quickly do the winners change?

For each interval show the percentage of contests ending in a replacement and the percentage of consecutive contests with a different winning incumbent. The count of winning IDs can differ from the count of IDs trained. Changes of winner use only adjacent contests in the same interval. The replacement rate of each control matches its policy exactly.

| Seed and start | Ticks | Replaced (%) | Winner changed (%) | Trained | Won | Busiest active (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 0–1k | 55.93 | 75.86 | 18 | 15 | 51.17 |
| 1 · Warm | 1k–5k | 50.83 | 67.36 | 20 | 19 | 31.69 |
| 1 · Warm | 5k–10k | 47.67 | 74.58 | 20 | 20 | 23.54 |
| 1 · Warm | 10k–20k | 50.33 | 69.28 | 20 | 20 | 33.35 |
| 1 · Warm | 35k–60k | 52.13 | 69.51 | 20 | 20 | 21.01 |
| 1 · Warm | 395k–420k | 51.67 | 68.31 | 20 | 20 | 19.57 |
| 1 · Cold | 0–1k | 45.76 | 43.10 | 18 | 9 | 73.45 |
| 1 · Cold | 1k–5k | 57.08 | 58.16 | 20 | 20 | 25.69 |
| 1 · Cold | 5k–10k | 50.00 | 57.53 | 20 | 20 | 27.51 |
| 1 · Cold | 10k–20k | 47.17 | 47.75 | 20 | 20 | 29.03 |
| 1 · Cold | 35k–60k | 15.67 | 8.54 | 20 | 2 | 100.00 |
| 1 · Cold | 395k–420k | 41.27 | 13.74 | 20 | 18 | 51.98 |
| 2 · Warm | 0–1k | 62.71 | 72.41 | 19 | 17 | 46.16 |
| 2 · Warm | 1k–5k | 54.17 | 69.46 | 20 | 20 | 26.12 |
| 2 · Warm | 5k–10k | 53.00 | 69.23 | 20 | 20 | 24.78 |
| 2 · Warm | 10k–20k | 49.17 | 70.95 | 20 | 20 | 23.64 |
| 2 · Warm | 35k–60k | 54.00 | 71.31 | 20 | 20 | 19.28 |
| 2 · Warm | 395k–420k | 52.00 | 72.11 | 20 | 20 | 23.26 |
| 2 · Cold | 0–1k | 45.76 | 37.93 | 19 | 5 | 80.81 |
| 2 · Cold | 1k–5k | 53.75 | 55.23 | 20 | 20 | 28.41 |
| 2 · Cold | 5k–10k | 51.00 | 56.86 | 20 | 20 | 28.08 |
| 2 · Cold | 10k–20k | 52.50 | 54.92 | 20 | 20 | 24.62 |
| 2 · Cold | 35k–60k | 12.13 | 41.96 | 20 | 2 | 100.00 |
| 2 · Cold | 395k–420k | 45.07 | 34.02 | 20 | 20 | 48.29 |

| Full run | IDs trained | Swaps | Rate (%) | Best out | Middle out | Worst out | Longest win streak | Longest idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 20 | 12995 | 51.57 | 5416 | 0 | 7579 | 16 | 4317 |
| 1 · Warm random | 20 | 12995 | 51.57 | 4279 | 4328 | 4388 | 12 | 5010 |
| 1 · Cold | 20 | 8974 | 35.61 | 815 | 0 | 8159 | 1048 | 33203 |
| 1 · Cold random | 20 | 8974 | 35.61 | 2995 | 2957 | 3022 | 76 | 27623 |
| 2 · Warm | 20 | 13371 | 53.06 | 5767 | 0 | 7604 | 12 | 4045 |
| 2 · Warm random | 20 | 13371 | 53.06 | 4480 | 4375 | 4516 | 11 | 5447 |
| 2 · Cold | 20 | 8570 | 34.01 | 1138 | 0 | 7432 | 525 | 29307 |
| 2 · Cold random | 20 | 8570 | 34.01 | 2851 | 2772 | 2947 | 89 | 19490 |

An idle spell counts eligible update opportunities. A winning streak counts successive contests. Each entry below starts when an outsider displaces the worst incumbent. A win counts only on a subsequent contest in the same uninterrupted stay. In the random controls, entrants can have any error. A stay without a later verdict offers no opportunity to win.

| Worst-slot arrivals | Entries | Observed | Won | ≥3 chances | Won 3 in a row | Longest streak |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 7579 | 7579 | 5234 | 5008 | 725 | 11 |
| 1 · Warm random | 4388 | 4388 | 3121 | 3030 | 523 | 9 |
| 1 · Cold | 8159 | 8158 | 277 | 3711 | 39 | 1048 |
| 1 · Cold random | 3022 | 3022 | 1854 | 2266 | 590 | 76 |
| 2 · Warm | 7604 | 7604 | 5430 | 5023 | 716 | 12 |
| 2 · Warm random | 4516 | 4516 | 3256 | 3119 | 489 | 8 |
| 2 · Cold | 7432 | 7431 | 740 | 4012 | 100 | 64 |
| 2 · Cold random | 2947 | 2947 | 1865 | 2260 | 584 | 83 |

## How quickly do forecasts improve?

![Held-out forecast accuracy at every save](images/learning_420000.png)

Every save below measures the actual team at that checkpoint. Each score is a percentage. The zero checkpoint follows calibration and precedes the first update. The first 32 frames count toward 1k.

| Unseen +16 | 0 | 1k | 5k | 10k | 20k |
|---|---:|---:|---:|---:|---:|
| 1 · Warm | 17.09 | 14.16 | 10.78 | 12.14 | 14.92 |
| 1 · Warm random | 17.09 | 14.79 | 12.86 | 11.35 | 13.32 |
| 1 · Cold | 0.53 | 0.55 | 0.50 | 0.55 | 0.53 |
| 1 · Cold random | 0.53 | 0.55 | 0.50 | 0.55 | 0.53 |
| 2 · Warm | 16.75 | 14.71 | 11.22 | 12.21 | 13.40 |
| 2 · Warm random | 16.75 | 13.10 | 12.31 | 13.39 | 14.51 |
| 2 · Cold | 0.53 | 0.48 | 0.50 | 0.53 | 0.50 |
| 2 · Cold random | 0.53 | 0.50 | 0.46 | 0.48 | 0.48 |

| Unseen +16 | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 14.95 | 15.85 | 14.18 | 12.03 | 14.29 | 12.49 |
| 1 · Warm random | 13.77 | 15.82 | 14.53 | 11.77 | 14.04 | 12.45 |
| 1 · Cold | 0.31 | 0.18 | 0.02 | 0.00 | 0.07 | 0.13 |
| 1 · Cold random | 0.55 | 0.39 | 0.35 | 0.50 | 0.42 | 0.33 |
| 2 · Warm | 11.25 | 12.01 | 11.46 | 10.21 | 10.76 | 14.21 |
| 2 · Warm random | 11.91 | 11.37 | 14.01 | 9.58 | 11.71 | 13.72 |
| 2 · Cold | 0.04 | 0.02 | 0.02 | 0.02 | 0.07 | 0.02 |
| 2 · Cold random | 0.35 | 0.24 | 0.11 | 0.09 | 0.11 | 0.22 |

| Unseen +16 | 120k | 240k | 360k | 395k | 400k | 405k | 410k | 415k | 420k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 13.98 | 17.47 | 14.24 | 17.20 | 18.74 | 15.08 | 13.78 | 15.54 | 13.85 |
| 1 · Warm random | 14.71 | 17.31 | 15.05 | 18.35 | 18.87 | 14.86 | 14.09 | 15.45 | 14.49 |
| 1 · Cold | 0.09 | 0.07 | 0.09 | 0.68 | 0.15 | 0.26 | 0.15 | 0.13 | 0.20 |
| 1 · Cold random | 0.04 | 0.13 | 0.39 | 0.28 | 0.61 | 0.29 | 0.46 | 0.26 | 0.59 |
| 2 · Warm | 13.48 | 15.01 | 14.75 | 15.26 | 13.70 | 15.04 | 13.15 | 15.63 | 14.97 |
| 2 · Warm random | 11.29 | 14.80 | 14.27 | 14.84 | 15.06 | 15.26 | 12.45 | 15.69 | 15.06 |
| 2 · Cold | 0.13 | 0.02 | 0.15 | 0.55 | 0.22 | 0.46 | 0.20 | 0.81 | 0.37 |
| 2 · Cold random | 0.02 | 0.42 | 0.48 | 0.86 | 0.55 | 0.72 | 0.22 | 0.97 | 0.86 |

The first crossing is when Cold reached or exceeded the reference minus two points at a save on unseen +16. The sustained crossing is the first save meeting that condition with all later saves also meeting it. A crossing at the final save has no subsequent test.

| Reference for Cold | First crossing | Sustained crossing | Later saves |
|---|---:|---:|---:|
| 1 · Warm | — | — | — |
| 1 · Dense | — | — | — |
| 2 · Warm | — | — | — |
| 2 · Dense | — | — | — |

Cold never came within two points of Warm or Dense at any save. The early switches let every predictor train. The stable pairs that followed did not predict well on the held-out combinations. In the final six saves, even the highest unseen +16 score for Cold was only 0.81%. The early mixing and later concentration are observations from one trajectory per seed. They do not establish how changing the frequency of swaps would affect learning.

### Does error-based replacement help?

| 35k–60k (pp) | Mean | Omit one | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 0.23 | 0.04 to 0.35 | 1.18 | 0.02 | -0.35 | 0.26 | 0.25 | 0.04 |
| 1 · Cold | -0.31 | -0.33 to -0.27 | -0.24 | -0.22 | -0.33 | -0.50 | -0.35 | -0.20 |
| 2 · Warm | -0.40 | -0.61 to 0.03 | -0.66 | 0.64 | -2.54 | 0.63 | -0.94 | 0.48 |
| 2 · Cold | -0.15 | -0.18 to -0.12 | -0.31 | -0.22 | -0.09 | -0.07 | -0.04 | -0.20 |

| 395k–420k (pp) | Mean | Omit one | 395k | 400k | 405k | 410k | 415k | 420k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | -0.32 | -0.43 to -0.15 | -1.14 | -0.13 | 0.22 | -0.31 | 0.09 | -0.64 |
| 1 · Cold | -0.15 | -0.26 to -0.09 | 0.39 | -0.46 | -0.02 | -0.31 | -0.13 | -0.39 |
| 2 · Warm | -0.10 | -0.26 to 0.15 | 0.41 | -1.36 | -0.22 | 0.70 | -0.06 | -0.09 |
| 2 · Cold | -0.26 | -0.31 to -0.21 | -0.31 | -0.33 | -0.26 | -0.02 | -0.15 | -0.48 |

These are percentage-point differences from the random control, paired by seed and save. The decision threshold is two points in both seeds for the same initialization. The controls inherit the replacement schedule, including the intervals without a swap. This tests whom to replace at those times. It does not isolate the benefit of varying the replacement rate.

In the final six saves the mean differences from random replacement were negative for both initializations in both seeds. The gaps were small and some individual saves favored the error-based policy. The biggest late gain at any of those saves was 0.70 points. Warm improved relative to its early average but its random control improved too. At precisely 420k, dropping the last vote hurt both Warm teams and helped both Cold teams. Those single-checkpoint differences do not settle how many votes to use.

![Held-out predictions from the selected trios](images/forecast_420000.png)

Assignment 0 is the old shade-to-motion mapping. Assignments 1 and 2 alternate during training. The remaining three combine familiar shades and motions in new ways. Joint accuracy requires all three squares visible enough and all three correct. The last column tests the first two ranked IDs alone at the exact endpoint, holding the checkpoint fixed. A positive value means removing the third vote helped.

| 35k–60k (%) | Old +16 | Current +16 | Unseen +8 | +16 | +32 | Joint +16 | Two − three (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 12.44 | 14.54 | 51.29 | 13.96 | 2.12 | 0.28 | 1.53 |
| 1 · Warm random | 12.92 | 14.25 | 51.54 | 13.73 | 2.19 | 0.18 | 0.40 |
| 1 · Cold | 0.11 | 0.07 | 0.39 | 0.12 | 0.09 | 0.00 | 0.00 |
| 1 · Cold random | 0.47 | 0.37 | 0.88 | 0.42 | 0.27 | 0.00 | 0.00 |
| 1 · Dense | 14.33 | 16.54 | 53.81 | 16.39 | 2.87 | 0.34 | — |
| 2 · Warm | 11.02 | 11.61 | 53.37 | 11.65 | 1.46 | 0.26 | -0.50 |
| 2 · Warm random | 11.40 | 11.78 | 53.81 | 12.05 | 1.54 | 0.38 | -0.02 |
| 2 · Cold | 0.08 | 0.05 | 0.34 | 0.03 | 0.06 | 0.00 | 0.50 |
| 2 · Cold random | 0.21 | 0.14 | 0.59 | 0.19 | 0.10 | 0.00 | -0.07 |
| 2 · Dense | 14.40 | 15.39 | 55.85 | 15.21 | 1.95 | 0.54 | — |

| 395k–420k (%) | Old +16 | Current +16 | Unseen +8 | +16 | +32 | Joint +16 | Two − three (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 13.28 | 16.98 | 55.48 | 15.70 | 2.51 | 0.39 | -0.90 |
| 1 · Warm random | 13.24 | 17.06 | 55.11 | 16.02 | 2.57 | 0.49 | -0.37 |
| 1 · Cold | 0.22 | 0.37 | 1.28 | 0.26 | 0.16 | 0.00 | 0.15 |
| 1 · Cold random | 0.21 | 0.47 | 2.39 | 0.42 | 0.15 | 0.00 | -0.07 |
| 1 · Dense | 14.33 | 16.54 | 53.81 | 16.39 | 2.87 | 0.34 | — |
| 2 · Warm | 13.36 | 15.30 | 57.73 | 14.62 | 2.06 | 0.41 | -1.25 |
| 2 · Warm random | 13.13 | 15.31 | 57.68 | 14.73 | 2.10 | 0.58 | 0.18 |
| 2 · Cold | 0.47 | 0.43 | 7.59 | 0.43 | 0.11 | 0.00 | 0.42 |
| 2 · Cold random | 0.61 | 0.63 | 9.40 | 0.69 | 0.17 | 0.00 | 0.15 |
| 2 · Dense | 14.40 | 15.39 | 55.85 | 15.21 | 1.95 | 0.54 | — |

## Can the bank hide forgetting?

After launch we added a frozen diagnostic. We asked every predictor to forecast alone and also kept the initial three IDs together while using their updated weights. This separates changes to the original trio from which IDs occupy the seats at the checkpoint. The comparison depends on which trio is held fixed.

Warm previously trained on assignment 0. Cold began after its withdrawal, so its old-assignment score measures generalization. Both use a frozen codec that already saw 0. The cold starting forecast repeats the last latent state. These runs do not measure acquisition of the withdrawn task by a fresh model followed by forgetting.

| 60k · single IDs | Old start (%) | Old end (%) | Lost ≥2 pp | Max drop (pp) | Current start (%) | Current end (%) | Unused IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 15.13 | 12.10 | 13 | 6.04 | 15.71 | 13.01 | 0 |
| 1 · Warm random | 15.13 | 11.88 | 15 | 5.98 | 15.71 | 12.76 | 0 |
| 1 · Cold | 0.53 | 0.47 | 0 | 0.39 | 0.49 | 0.39 | 0 |
| 1 · Cold random | 0.53 | 0.35 | 0 | 0.46 | 0.49 | 0.29 | 0 |
| 2 · Warm | 14.07 | 11.85 | 12 | 5.31 | 14.61 | 12.65 | 0 |
| 2 · Warm random | 14.07 | 11.76 | 11 | 5.06 | 14.61 | 12.38 | 0 |
| 2 · Cold | 0.53 | 0.31 | 0 | 0.46 | 0.53 | 0.24 | 0 |
| 2 · Cold random | 0.53 | 0.19 | 0 | 0.53 | 0.53 | 0.20 | 0 |

| 60k · old +16 | Start (%) | Same IDs (%) | Selected (%) | Weights (pp) | Selection (pp) | Kept by same IDs | New hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 16.83 | 11.70 | 11.50 | -5.12 | -0.20 | 96 of 256 | 82 |
| 1 · Warm random | 16.83 | 10.98 | 12.30 | -5.85 | 1.31 | 76 of 256 | 91 |
| 1 · Cold | 0.53 | 0.53 | 0.07 | 0.00 | -0.46 | 8 of 8 | 0 |
| 1 · Cold random | 0.53 | 0.33 | 0.33 | -0.20 | 0.00 | 2 of 8 | 3 |
| 2 · Warm | 15.98 | 13.54 | 12.82 | -2.44 | -0.72 | 121 of 243 | 85 |
| 2 · Warm random | 15.98 | 13.74 | 12.17 | -2.24 | -1.58 | 124 of 243 | 85 |
| 2 · Cold | 0.53 | 0.00 | 0.13 | -0.53 | 0.13 | 0 of 8 | 0 |
| 2 · Cold random | 0.53 | 0.20 | 0.07 | -0.33 | -0.13 | 0 of 8 | 3 |

| 420k · single IDs | Old start (%) | Old end (%) | Lost ≥2 pp | Max drop (pp) | Current start (%) | Current end (%) | Unused IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 15.13 | 11.79 | 17 | 5.84 | 15.71 | 15.27 | 0 |
| 1 · Warm random | 15.13 | 12.43 | 13 | 4.79 | 15.71 | 16.02 | 0 |
| 1 · Cold | 0.53 | 0.97 | 0 | 0.46 | 0.49 | 1.17 | 0 |
| 1 · Cold random | 0.53 | 0.41 | 0 | 0.39 | 0.49 | 0.57 | 0 |
| 2 · Warm | 14.07 | 12.31 | 10 | 5.12 | 14.61 | 13.81 | 0 |
| 2 · Warm random | 14.07 | 12.39 | 9 | 4.21 | 14.61 | 14.29 | 0 |
| 2 · Cold | 0.53 | 0.89 | 0 | 0.46 | 0.53 | 0.94 | 0 |
| 2 · Cold random | 0.53 | 0.60 | 0 | 0.26 | 0.53 | 0.62 | 0 |

| 420k · old +16 | Start (%) | Same IDs (%) | Selected (%) | Weights (pp) | Selection (pp) | Kept by same IDs | New hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Warm | 16.83 | 12.82 | 11.31 | -4.00 | -1.51 | 92 of 256 | 103 |
| 1 · Warm random | 16.83 | 13.54 | 11.37 | -3.28 | -2.17 | 92 of 256 | 114 |
| 1 · Cold | 0.53 | 0.07 | 0.13 | -0.46 | 0.07 | 0 of 8 | 1 |
| 1 · Cold random | 0.53 | 0.20 | 0.26 | -0.33 | 0.07 | 0 of 8 | 3 |
| 2 · Warm | 15.98 | 13.54 | 12.29 | -2.44 | -1.25 | 113 of 243 | 93 |
| 2 · Warm random | 15.98 | 13.74 | 13.08 | -2.24 | -0.66 | 111 of 243 | 98 |
| 2 · Cold | 0.53 | 0.26 | 0.59 | -0.26 | 0.33 | 0 of 8 | 4 |
| 2 · Cold random | 0.53 | 0.33 | 0.86 | -0.20 | 0.53 | 0 of 8 | 5 |

Individual means weight the 20 predictors equally. The maximum drop is signed, so a negative value means even the least improved predictor got better. Kept hits and new hits use counts pooled across recordings. The original trio’s change plus the difference due to selection equals the change of the deployed team before rounding.

At 420k the original Warm trios lost 4.00 and 2.44 points on the withdrawn mapping. Changing to the selected trios cost another 1.51 and 1.25 points. Looking at all 20 predictors separately, 17 and 10 lost at least two points there. The mean individual scores fell less on the current mappings, from 15.71% to 15.27% and from 14.61% to 13.81%. The two warm random controls also lost accuracy on the withdrawn mapping.

This is evidence of partial loss on the old mapping. The decline on the old mapping was present even with the original IDs. On current mappings both runs also lost accuracy when averaged over the 20 individual predictors. Conflicting shade rules, a more general decline and changes to the selected group can all contribute. We cannot infer catastrophic forgetting from the team score alone. Every individual learned at some time in each run, so no untouched predictor acts as a control.

## How the comparison works

Each bank has 20 six-layer Transformers with 2,699,200 parameters each. All see the same 64 × 64 grayscale video through a frozen encoder and decoder from [vm-00207](../00207-composite/README.md). A four-frame clip becomes 16 spatial vectors of 64 numbers each. Six clips provide the history. Each predictor forecasts changes from the last code for the next two clips. Its training loss adds mean squared code and pixel errors. At test time the team averages the three predicted changes with equal weights before decoding. The next block receives the predicted codes. The only input from the real video is the initial 24 frames.

For each seed, all four arms use episodes 120 through 959 of the same [vm-00212](../00212-latest/README.md) stream. Each 500-tick episode gives 469 complete 32-frame windows. Each new window triggers one update for each of the three incumbents. There is no replay. AdamW runs at 0.00003 without weight decay. Inactive weights and optimizer states stay fixed. The optimizer clock belongs to each predictor. Warm imports both its weights and its clock and moments. Cold draws each predictor independently, with the model's standard zero output projection. This makes the first forecasts identical despite the different internal weights.

The initial 20 forecasts use the first history. Eight frames later the two lowest errors and the highest error choose the first team, with ties resolved by ID. This includes a look at the first training target before the first update. Subsequent contests start every 16 ticks within the episode. One outsider predicts without training. Its forecast and the three incumbent forecasts are recorded before observing their targets. At the verdict eight ticks later the outgoing team learns on the completed window. The new ranking by individual pixel error takes effect for the next update. Challengers are sampled without replacement until a swap or a complete sweep. Episode cuts drop the history and preserve the active IDs.

Evaluation uses 128 starts for each assignment and recording on 1001 and 3001–3003. The detector sees only predicted pixels. A hit needs the correct shade and a center within two pixels of truth for a square at least half visible. We average recording and assignment rates equally within each group. The final test set remains closed. The two seeds are a pilot. Adjacent saves share a training history and evaluation footage.

## Reproduction

Run in this directory with the archived [vm-00207](../00207-composite/README.md), [vm-00212](../00212-latest/README.md) and [vm-00217](../00217-clock/README.md) results. The Makefile lists the input folders and both Python environments. Use a fresh output directory.

```sh
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j4 run
make score memory tables check media verify
```

The eight lives contain 3,151,680 complete windows. Each window trains three incumbents. Each life has 25,199 contests after calibration. In this run the random controls began reading the paired policy's completed 1k blocks as they became available. The Makefile waits for the paired policy to finish before training its control. In both cases the control reads the same list of swap times.

On GPU 1 two jobs stopped with CUDA illegal memory access errors. The last complete logs were at 171k for Cold random seed 2 and 240k for Cold seed 2. We restarted each from its original initialization. We checked every earlier checkpoint, calibration and 60k training, optimizer and contest archive byte for byte. All earlier logged metrics agreed except elapsed time. The random control continued to read complete swap decisions, with an identical prefix verified against the new run.

The training audit checks the choice and timing of every contest, the full update schedule, sampled pixel errors every 500 contests, frozen visual weights, starting weights and private update counts. A separate scorer recomputes hits from forecast pixels. We checked the single-model and fixed-team probes against the original active-team predictions.

A clean export of `exp/vm-00218` matched the recorded source and configuration hashes, passed all 311 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, individual memory probes and movie sources. All six summaries, six figures and four videos matched byte for byte. We repeated the evaluations from the saved checkpoints. The eight full training runs were not repeated.

## Next

Before testing further selection rules, check that a cold predictor can learn useful motion from these frozen codes in the available training budget. Compare one predictor receiving every update with a bank sharing those updates. To measure forgetting from a fresh start, require that the skill is acquired before removing the corresponding input.
