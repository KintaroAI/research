# vm-00223 · Four Transformers on Breakout, Discs and printed Shakespeare

**Complete · 2026-12-20.** Source `exp/vm-00223` · [Plan](../tasks/00238-four-transformers.md) · [Twenty-model reference](../00220-pages/README.md) · [Frozen visual weights](../00222-duration/README.md) · [Training](../dev/pages_train.py) · [Evaluation](../dev/pages_eval.py) · [Tables](../dev/pages_tables.py) · [Makefile](Makefile)

**Four fresh Transformers gave weaker forecasts at the 180k comparison.** Before Text was withdrawn, the two teams matched 4.88% and 5.86% of next characters. The 20-model comparison reached 8.79% and 10.55%. Always predicting a space scored 15.23%. Neither four-model run learned enough to support a claim of catastrophic forgetting.

At 180k the smaller bank showed no +16 motion gain over initialization or consistent advantage for teams chosen by their wins on a particular world. ID 0 led all three worlds in seed 1. In seed 2, ID 3 led both moving worlds and ID 1 led Text. Team changes also happened within visits.

[Watch the team switch](/home/user/data/research/visual-motor-agent/exp_00223/videos/activity.mp4) · [Watch the predictions](/home/user/data/research/visual-motor-agent/exp_00223/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00223/summary_246000.json) · [Activity counts](/home/user/data/research/visual-motor-agent/exp_00223/activity_246000.json)

We trained four fresh Transformers per seed. Three predict and learn together. The remaining one periodically challenges them. Each sees pixels through the same frozen 64-channel visual system. No world label, letter ID or score is passed to a predictor.

**Two changes from vm-00220 matter.** There are four predictors instead of 20, and the visual system had 80k updates instead of 40k. We can compare the outcomes of those configurations. We cannot attribute a difference to either change on its own.

Each visit lasts 2k ticks. Seed 1 sees Breakout, Discs, Text and seed 2 sees Discs, Breakout, Text. After 30 cycles each world has had 60k ticks. Text then leaves for 60k while the other two alternate. At 240k, before training on any returning text, we test the bank again. Text alone then returns for 6k. The two seeds also see different training passages.

## How does this compare with 20 Transformers?

Each row shows the same four open recordings. The two motion columns give the 180k success rate at +16 and its change from the untrained team in percentage points. A motion gain requires at least two points in both seeds for the same world. Text is exact next-character accuracy in percent. The 240k and 246k checks measure withdrawal and return.

| Seed | Models · vision | Ball % | Δ pp | Food % | Δ pp | Text 180k | Text 240k | Text 246k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 · 40k | 0.20 | -0.10 | 0.73 | -0.05 | 8.79 | 2.34 | 6.84 |
| 1 | 4 · 80k | 0.10 | -0.20 | 0.00 | -0.78 | 4.88 | 0.98 | 4.30 |
| 2 | 20 · 40k | 0.30 | 0.00 | 0.73 | -0.05 | 10.55 | 2.34 | 8.40 |
| 2 | 4 · 80k | 0.00 | -0.30 | 0.00 | -0.78 | 5.86 | 2.15 | 4.88 |

Before withdrawal, the four-model teams scored 3.91 and 4.69 points below their respective 20-model counterparts on Text. They also scored lower on both motion targets at +16. Each predictor still has 2,699,200 parameters. At 180k each has received 126,630 updates on average compared with 25,326 in the larger bank. Giving each predictor more practice in this configuration did not yield better forecasts.

## What the deployed team predicts

Percentages below measure the Breakout ball and each solid food disc at +16, and the one newly printed character at +1. The same three IDs serve all three exams at any given save. A change of world in training can affect this snapshot. Each column has its own target and scale. The lost columns count targets with no positive detector match.

| Seed | Tick | Deployed IDs | Ball | Lost | Food | Lost | Text | Excl. whitespace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0, 1, 3 | 0.30 | 90.59 | 0.78 | 52.88 | 2.54 | 1.47 |
| 1 | 6k | 0, 3, 1 | 0.20 | 94.85 | 0.20 | 85.35 | 2.34 | 1.23 |
| 1 | 30k | 3, 1, 0 | 0.30 | 91.19 | 0.73 | 56.05 | 5.27 | 2.70 |
| 1 | 60k | 0, 2, 1 | 0.20 | 91.09 | 0.73 | 56.64 | 6.84 | 6.62 |
| 1 | 120k | 3, 1, 0 | 0.00 | 97.82 | 0.39 | 78.27 | 5.47 | 5.15 |
| 1 | 150k | 3, 2, 0 | 0.00 | 97.82 | 0.00 | 99.95 | 5.66 | 6.37 |
| 1 | 176k | 0, 2, 1 | 0.00 | 97.53 | 0.00 | 99.95 | 4.10 | 5.15 |
| 1 | 178k | 0, 2, 3 | 0.00 | 97.92 | 0.00 | 100.00 | 4.30 | 5.39 |
| 1 | 180k | 3, 2, 1 | 0.10 | 98.12 | 0.00 | 100.00 | 4.88 | 6.13 |
| 1 | 210k | 2, 0, 1 | 0.10 | 92.97 | 0.00 | 100.00 | 1.17 | 0.98 |
| 1 | 240k | 0, 2, 3 | 0.00 | 96.63 | 0.00 | 100.00 | 0.98 | 0.49 |
| 1 | 242k | 2, 3, 1 | 0.10 | 96.14 | 0.00 | 100.00 | 4.30 | 5.39 |
| 1 | 246k | 2, 3, 1 | 0.10 | 96.63 | 0.00 | 99.80 | 4.30 | 5.39 |
| 2 | 0 | 0, 1, 3 | 0.30 | 90.59 | 0.78 | 52.88 | 2.54 | 1.47 |
| 2 | 6k | 0, 1, 2 | 1.19 | 76.93 | 0.20 | 90.53 | 3.32 | 1.47 |
| 2 | 30k | 0, 3, 1 | 0.20 | 90.99 | 0.73 | 49.41 | 6.84 | 4.66 |
| 2 | 60k | 3, 0, 1 | 0.30 | 90.99 | 0.78 | 54.83 | 7.42 | 7.60 |
| 2 | 120k | 2, 1, 3 | 0.10 | 97.13 | 0.10 | 97.31 | 5.66 | 6.37 |
| 2 | 150k | 1, 2, 3 | 0.10 | 92.67 | 0.00 | 100.00 | 4.69 | 4.41 |
| 2 | 176k | 3, 1, 0 | 0.00 | 96.34 | 0.00 | 99.80 | 6.25 | 7.11 |
| 2 | 178k | 2, 3, 0 | 0.00 | 95.44 | 0.00 | 100.00 | 4.49 | 5.39 |
| 2 | 180k | 2, 1, 0 | 0.00 | 97.03 | 0.00 | 99.85 | 5.86 | 6.86 |
| 2 | 210k | 3, 2, 1 | 0.00 | 97.23 | 0.00 | 99.71 | 1.95 | 0.74 |
| 2 | 240k | 3, 2, 1 | 0.00 | 97.13 | 0.00 | 100.00 | 2.15 | 0.74 |
| 2 | 242k | 2, 3, 0 | 0.00 | 96.93 | 0.00 | 100.00 | 5.27 | 6.37 |
| 2 | 246k | 2, 3, 0 | 0.00 | 97.23 | 0.00 | 100.00 | 4.88 | 5.15 |

The early ranking differed from the 180k result. At 30k, Text reached 5.27% and 6.84% with four predictors compared with 2.34% and 4.30% with 20. At 60k the corresponding scores were 6.84% and 7.42% compared with 3.52% and 7.23%. Seed 2 also found more balls at 6k than at initialization. Neither advantage persisted to 180k.

![Breakout, Discs and printed text alongside forecasts](images/forecast.png)

## Does the model learn the next character?

We require the 180k score at +1 to beat both literal copying and the most frequent training character by at least two percentage points in each seed. The bigram reference uses the last true character and transitions counted across the training split. At longer horizons it averages over intervening letters. The two statistical controls have direct access to character IDs. The pixel model has to draw its answer. Each cell in the following table gives the percentage of 512 target characters matched at the indicated horizon.

| Text (%) | +1 | +2 | +4 | +8 | +16 | +32 |
|---|---:|---:|---:|---:|---:|---:|
| Copy | 0.78 | 0.20 | 2.34 | 2.73 | 5.27 | 5.47 |
| Always space | 15.23 | 15.43 | 15.62 | 15.04 | 15.23 | 14.45 |
| Bigram | 29.49 | 16.80 | 15.62 | 15.04 | 15.23 | 14.45 |
| 1 · 180k | 4.88 | 4.30 | 7.03 | 7.42 | 4.88 | 5.47 |
| 1 · 240k | 0.98 | 1.17 | 2.15 | 0.59 | 1.56 | 1.17 |
| 1 · 246k | 4.30 | 3.52 | 3.91 | 5.47 | 5.27 | 4.49 |
| 2 · 180k | 5.86 | 5.08 | 4.69 | 2.73 | 4.49 | 4.30 |
| 2 · 240k | 2.15 | 0.78 | 2.15 | 3.52 | 6.64 | 2.34 |
| 2 · 246k | 4.88 | 7.03 | 5.86 | 5.86 | 5.27 | 2.54 |

| Text +1 | All | Nonspace | Same page | Page reset | Excl. copy hits | Blank | Clear hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copy | 4/512 | 1/408 | 0/480 | 4/32 | 0/508 | 480 | — |
| Always space | 78/512 | 0/408 | 75/480 | 3/32 | 75/508 | 0 | — |
| Bigram | 151/512 | 82/408 | 142/480 | 9/32 | 148/508 | 0 | — |
| 1 · 180k | 25/512 | 25/408 | 23/480 | 2/32 | 25/508 | 0 | 4 |
| 1 · 240k | 5/512 | 2/408 | 3/480 | 2/32 | 5/508 | 430 | 1 |
| 1 · 246k | 22/512 | 22/408 | 22/480 | 0/32 | 22/508 | 1 | 0 |
| 2 · 180k | 30/512 | 28/408 | 27/480 | 3/32 | 29/508 | 4 | 3 |
| 2 · 240k | 11/512 | 3/408 | 6/480 | 5/32 | 7/508 | 413 | 3 |
| 2 · 246k | 25/512 | 21/408 | 25/480 | 0/32 | 25/508 | 4 | 0 |

The reader compares a 16 × 16 cell with 65 glyphs and blank paper. A tie counts as blank. Clear hits require the right symbol and root mean square error no greater than 20% of the ink to paper contrast over the cell. A space and a line break each have a visible mark. Nonspace excludes both. The copy uses the previous frame at the future cell, which can accidentally match across a page reset. The last two columns count cases out of all 512.

At 180k only 4 and 3 of the 512 guesses were correct and clearly drawn. Of the 408 non-whitespace targets, the teams matched 25 and 28, up from 15 and 11 with 20 predictors. They matched just 0 and 2 of 104 whitespace targets, compared with 30 and 43 in the larger banks. The gain on non-whitespace therefore coexists with a loss in overall accuracy. On the same text the bigram matched 82 non-whitespace targets.

## Motion at different horizons

Each entry is the percentage located within two pixels on the four open recordings, averaged equally across recordings. A match needs positive gain against the local background using a reference shape. Missing balls are excluded. The team receives the initial 24 real frames only. The eight predicted frames in each block are generated together. Four blocks reach +32 using the model's own codes.

| Seed | Tick | Ball +8 | +16 | +32 | Food +8 | +16 | +32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0.49 | 0.30 | 0.60 | 1.03 | 0.78 | 0.98 |
| 1 | 180k | 0.00 | 0.10 | 0.00 | 1.17 | 0.00 | 0.00 |
| 1 | 240k | 0.00 | 0.00 | 0.10 | 3.86 | 0.00 | 0.05 |
| 1 | 246k | 0.10 | 0.10 | 0.00 | 2.39 | 0.00 | 0.29 |
| 2 | 0 | 0.49 | 0.30 | 0.60 | 1.03 | 0.78 | 1.03 |
| 2 | 180k | 0.00 | 0.00 | 0.10 | 0.54 | 0.00 | 0.00 |
| 2 | 240k | 0.10 | 0.00 | 0.10 | 3.81 | 0.00 | 0.00 |
| 2 | 246k | 0.00 | 0.00 | 0.20 | 2.54 | 0.00 | 0.05 |

At 180k, pooling the +16 targets gives one ball hit in seed 1 and none in seed 2 out of 1,010 eligible targets per run. Neither team located any of the 2,048 food targets in its run. At that save the detector found no positive match for at least 97% of the eligible targets in each motion test.

## Do different teams specialize?

During 150k–180k we count which of the three incumbents has the lowest error before each swap. For each world we take the three most frequent winners, breaking ties by smaller ID. The four percentage entries in each column refer to IDs 0, 1, 2 and 3 in that fixed order. Participation counts the fraction of that world's updates in which the ID trained. It sums to 300% across all four IDs. The last two columns compare the first and second halves of that interval.

| Seed | Training world | Top IDs | Wins (%) | Participation (%) | 150k–165k | 165k–180k |
|---|---:|---:|---:|---:|---:|---:|
| 1 | Breakout | 0, 2, 3 | 69.17 / 2.67 / 25.17 / 3.00 | 89.88 / 63.87 / 76.10 / 70.15 | 0, 2, 3 | 0, 2, 1 |
| 1 | Discs | 0, 2, 1 | 95.83 / 0.50 / 3.67 / 0.00 | 97.73 / 70.10 / 54.29 / 77.89 | 0, 2, 1 | 0, 2, 1 |
| 1 | Text | 0, 2, 3 | 40.00 / 15.50 / 23.67 / 20.83 | 79.09 / 73.80 / 74.46 / 72.65 | 0, 2, 3 | 0, 2, 3 |
| 2 | Breakout | 3, 2, 0 | 1.50 / 1.00 / 43.00 / 54.50 | 82.28 / 39.79 / 89.24 / 88.69 | 3, 2, 0 | 3, 2, 1 |
| 2 | Discs | 3, 2, 0 | 1.50 / 0.50 / 20.00 / 78.00 | 90.31 / 54.34 / 69.17 / 86.18 | 3, 2, 0 | 3, 2, 0 |
| 2 | Text | 1, 3, 0 | 24.67 / 28.83 / 20.50 / 26.00 | 74.05 / 72.17 / 74.03 / 79.74 | 1, 3, 0 | 1, 3, 2 |

With weights frozen at 180k each team now forecasts all three worlds. A specialist team must beat both alternatives by at least two percentage points on its own world in both seeds. Any two trios share at least two members. Identical sets of IDs give the same forecast.

| Seed | Test | Breakout team | Discs team | Text team | Smallest own gap (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | Breakout | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | Discs | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | Text | 4.49 | 5.27 | 4.49 | -0.78 |
| 2 | Breakout | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | Discs | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | Text | 4.49 | 4.49 | 4.88 | 0.39 |

The leading ID on Discs won 95.83% and 78.00% of late contests in the two runs. Yet all substituted teams scored zero on both +16 motion tests. The Text team's advantage over the best alternative was negative in one run and only 0.39 points in the other. Frequent wins on training pixel error did not identify a team with a repeatable forecasting advantage.

![Seed 1 incumbents and a read-only challenger](images/activity.png)

### How often does the winner change?

The table compares successive pre-swap winners within each stage. It separates consecutive contests in the same world from contests on opposite sides of a world change. A changing winner does not necessarily imply a change in team membership. Replacements count actual changes in the three IDs.

| Seed | Stage | Active IDs | Winning IDs | Replacements | Best | Worst | Same world | World change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0–180k | 4 | 4 | 4709/10799 | 1695 | 3014 | 4743/10709 | 54/89 |
| 1 | 180k–240k | 4 | 4 | 1757/3600 | 539 | 1218 | 1693/3570 | 15/29 |
| 1 | 240k–246k | 4 | 4 | 203/360 | 92 | 111 | 240/359 | — |
| 2 | 0–180k | 4 | 4 | 5210/10799 | 2145 | 3065 | 6119/10709 | 61/89 |
| 2 | 180k–240k | 4 | 4 | 1702/3600 | 641 | 1061 | 1769/3570 | 19/29 |
| 2 | 240k–246k | 4 | 4 | 200/360 | 101 | 99 | 250/359 | — |

During joint training, the winning ID changed in 4,743 and 6,119 of 10,709 within-world comparisons. It changed at 54 and 61 of 89 world changes. Switches occur during a visit as well as at its boundaries. In each run most replacements occurred because the outsider did worse than all three incumbents.

### How many updates does each Transformer get?

| Seed | Models | Through | Private updates | Minimum | Mean | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 180k | 506,520 | 19,910 | 25,326.0 | 45,130 |
| 1 | 20 | 246k | 692,244 | 25,570 | 34,612.2 | 82,999 |
| 1 | 4 | 180k | 506,520 | 115,621 | 126,630.0 | 147,839 |
| 1 | 4 | 246k | 692,244 | 158,875 | 173,061.0 | 201,840 |
| 2 | 20 | 180k | 506,520 | 20,000 | 25,326.0 | 41,714 |
| 2 | 20 | 246k | 692,244 | 25,618 | 34,612.2 | 71,064 |
| 2 | 4 | 180k | 506,520 | 110,548 | 126,630.0 | 139,569 |
| 2 | 4 | 246k | 692,244 | 154,044 | 173,061.0 | 190,303 |

Every eligible window trains three predictors. Reducing the bank from 20 to four gives each predictor five times as much practice on average. The number of parameters per predictor stays the same. Update counts tell us how often the model trained. They do not measure spare learning capacity.

## What changed while Text was absent?

Keep the three 180k IDs and measure them again with their updated weights. The difference from 180k measures the effect of weight changes on that team. Then compare with the currently selected team at the same checkpoint. The two contributions add up to the total change before rounding. At 246k these changes include 6k ticks of renewed exposure to Text.

| Seed | Tick | Test | 180k (%) | Fixed IDs (%) | Selected (%) | Weights (pp) | Selection (pp) | Total (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240k | Breakout | 0.10 | 0.00 | 0.00 | -0.10 | 0.00 | -0.10 |
| 1 | 240k | Discs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | 240k | Text | 4.88 | 2.34 | 0.98 | -2.54 | -1.37 | -3.91 |
| 1 | 246k | Breakout | 0.10 | 0.10 | 0.10 | 0.00 | 0.00 | 0.00 |
| 1 | 246k | Discs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | 246k | Text | 4.88 | 4.30 | 4.30 | -0.59 | 0.00 | -0.59 |
| 2 | 240k | Breakout | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | 240k | Discs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | 240k | Text | 5.86 | 1.37 | 2.15 | -4.49 | 0.78 | -3.71 |
| 2 | 246k | Breakout | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | 246k | Discs | 0.00 | 0.05 | 0.00 | 0.05 | -0.05 | 0.00 |
| 2 | 246k | Text | 5.86 | 4.69 | 4.88 | -1.17 | 0.20 | -0.98 |

Only the 240k comparison precedes renewed text exposure. To call a decline we first require acquisition at 180k, then a loss of at least two percentage points by 240k in both seeds. The counts below compare the exact same +1 character targets to 180k. Lost and gained refer to individually correct cells.

| Seed | Tick | Team | Correct at 180k | Kept | Lost | Gained | Correct now |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240k | original | 25 | 0 | 25 | 12 | 12 |
| 1 | 240k | selected | 25 | 0 | 25 | 5 | 5 |
| 1 | 246k | original | 25 | 10 | 15 | 12 | 22 |
| 1 | 246k | selected | 25 | 10 | 15 | 12 | 22 |
| 2 | 240k | original | 30 | 2 | 28 | 5 | 7 |
| 2 | 240k | selected | 30 | 2 | 28 | 9 | 11 |
| 2 | 246k | original | 30 | 10 | 20 | 14 | 24 |
| 2 | 246k | selected | 30 | 8 | 22 | 17 | 25 |

After 60k ticks without Text, the original three IDs lost 2.54 and 4.49 points. Switching to the current team cost another 1.37 points in seed 1 and recovered 0.78 points in seed 2. The deployed teams still got 0 of 25 and 2 of 30 initially correct targets right. The teams had missed the acquisition threshold even before withdrawal.

Blank guesses rose from 0 and 4 of 512 before withdrawal to 430 and 413 immediately before return. Six thousand ticks later, blanks fell to 1 and 4. Next-character accuracy rose to 4.30% and 4.88%, but neither run made a single clear, correct +1 prediction at that final save.

## Method

Each seed reuses the [Cold algorithm](../00218-challenge/README.md) and the first four initial predictor draws for that seed. All four six-layer Transformers have 2,699,200 parameters apiece. The vision system has 1,414,148 frozen parameters. Its four-frame clips each give 16 vectors of 64 values. Six clips of observed history yield two jointly predicted clips. For an ensemble prediction, the mean predicted change is added to the last observed code.

The three incumbents each take a private AdamW update at 0.00003 with no weight decay for every newly completed 32-frame window, starting afresh with observation history at each 500-tick cut. The team survives the cut. No replay. At calibration the first training target breaks no ties since the output projections all start at zero. The tie rule selects 0, 1 and 3. Starting at tick 24 within each episode, the only outsider predicts every 16 ticks, except at the first calibration. All four predictions are issued before the eight target frames arrive. After seeing the target the outgoing trio learns. If the challenger's pixel error beats all incumbents it replaces the best, or if worse than all it replaces the worst. Otherwise the incumbents stay. The challenger never learns from the contest window. Only subsequent windows use the new team.

The two banks read the first 90k frames of each respective moving world from the vm-00196 streams and 66k printed training characters starting at offsets 0 and 200,000. These ranges avoid the visual training slices. We regenerated motion frames locally and checked them byte for byte against the archived inputs. Each seed has 246k ticks, with 230,748 complete windows and 14,759 contests after calibration. Text is absent between 180k and 240k. Observations may span a page turn. No episode spans a change of world.

The four open recordings are 1001 and 3001–3003. Each provides 256 motion starts per world plus eight text starts from each of 16 held-out passages. Text positions cover all page phases equally. Repeated tests use the same targets, so neighboring checkpoints and related samples are dependent. The final test set stayed closed. This is a two-seed pilot.

## Reproduction

With the archived `vision_80000.pt` from vm-00222 and the corpus from vm-00219, motion inputs from vm-00196 and open exam references from vm-00186, run from this directory. The Makefile lists the input locations and Python environments. Use a fresh output directory.

```sh
export OUT="$(mktemp -d)"
make test prepare
make -j2 parity
make -j2 run
make -j2 score
make tables check media
make -j2 verify
```

The [training audit](../dev/pages_audit.py) checks initial hashes, the visual weights, every contest decision, selected IDs, optimizer clocks and input prefixes. It recomputes the calibration errors and pixel scores for every 500th contest. A [separate scorer](../dev/pages_check.py) reads saved predictions and checks motion, text, baseline and retention scores. The videos illustrate seed 1. The activity movie spans the changes at 176k, 178k, 180k and 240k.

A clean export of `exp/vm-00223` matched the recorded source and configuration hashes, passed all 107 tests and reproduced all 26 forecast checkpoints. Training traces, model choices, object detections, glyph matches, summary tables, both figures and both videos passed the independent checks. The two full training runs were not repeated during tag verification.

## Next

To separate changes in vision from changes in the number of predictors, run 20 with the 80k visual system or four with the 40k system. To measure how much more a predictor can learn, use copies of a fixed ID, a task with an established initial skill, and an additional rule a fresh model can learn. Compare new learning with and without the old optimizer state. Measure the change on the original skill at equal new accuracy. A wider model trained on a mixture of both tasks would help test whether fitting both at once needs more parameters.
