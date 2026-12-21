# vm-00220 · Breakout, Discs and printed Shakespeare

**Complete · 2026-12-20.** Source `exp/vm-00220` · [Plan](../tasks/00235-three-worlds.md) · [Common vision](../00219-print/README.md) · [Training](../dev/pages_train.py) · [Evaluation](../dev/pages_eval.py) · [Tables](../dev/pages_tables.py) · [Makefile](Makefile)

**Text accuracy fell during withdrawal and partly recovered on return. The model never beat the simplest character-frequency control.** At 180k the two banks got 8.79% and 10.55% of new characters right, compared with 15.23% for always predicting a space. After 60k ticks without Text both banks scored 2.34%. After 6k ticks back on Text they scored 6.84% and 8.40%. The planned acquisition test failed, so we cannot conclude that the models catastrophically forgot a learned text skill.

The frequent winners differed across worlds. None of the three teams had a reproducible advantage on its own world. At 180k ball and food prediction at +16 did no better than at initialization in either run.

[Watch the team switch](/home/user/data/research/visual-motor-agent/exp_00220/videos/activity.mp4) · [Watch the predictions](/home/user/data/research/visual-motor-agent/exp_00220/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00220/summary_246000.json) · [Activity counts](/home/user/data/research/visual-motor-agent/exp_00220/activity_246000.json)

Two independently initialized banks of 20 Transformers each watch all three worlds. Only the three incumbents predict together and learn. They receive video through the same frozen 64-channel visual system. It reconstructed 99.96% of symbols when given the true clips on the earlier vision check. Here the problem is to predict the contents of a cell that has yet to appear. No world label, letter ID or score is passed to a predictor.

Each visit lasts 2k ticks. Seed 1 sees Breakout, Discs, Text and seed 2 sees Discs, Breakout, Text. After 30 cycles each world has had 60k ticks. Text then leaves for 60k while the other two alternate. At 240k, before training on any returning text, we test the bank again. Text alone then returns for 6k. The two seeds also see different training passages.

## What the deployed team predicts

Percentages below measure the Breakout ball and each solid food disc at +16, and the one newly printed character at +1. The same three IDs serve all three exams at any given save. A change of world in training can affect this snapshot. Each column has its own target and scale. The lost columns count targets with no positive detector match.

| Seed | Tick | Deployed IDs | Ball | Lost | Food | Lost | Text | Excl. whitespace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0, 1, 19 | 0.30 | 90.69 | 0.78 | 53.08 | 2.54 | 1.47 |
| 1 | 6k | 14, 12, 9 | 0.79 | 73.76 | 0.68 | 59.03 | 2.54 | 1.47 |
| 1 | 30k | 12, 7, 13 | 0.30 | 91.68 | 0.73 | 59.23 | 2.34 | 1.47 |
| 1 | 60k | 12, 3, 4 | 0.20 | 90.79 | 0.68 | 44.14 | 3.52 | 2.21 |
| 1 | 120k | 18, 4, 2 | 0.20 | 91.29 | 0.73 | 57.23 | 5.47 | 3.19 |
| 1 | 150k | 2, 13, 8 | 0.20 | 91.09 | 0.73 | 58.01 | 3.71 | 2.21 |
| 1 | 176k | 13, 4, 5 | 0.30 | 90.69 | 0.73 | 55.32 | 7.23 | 2.45 |
| 1 | 178k | 5, 17, 19 | 0.20 | 91.29 | 0.73 | 58.45 | 6.84 | 4.17 |
| 1 | 180k | 14, 8, 4 | 0.20 | 90.89 | 0.73 | 57.28 | 8.79 | 3.68 |
| 1 | 210k | 14, 15, 12 | 0.00 | 96.93 | 0.00 | 100.00 | 2.54 | 1.47 |
| 1 | 240k | 14, 9, 2 | 0.00 | 97.72 | 0.54 | 85.21 | 2.34 | 1.23 |
| 1 | 242k | 12, 5, 14 | 0.10 | 97.03 | 0.68 | 62.99 | 6.25 | 5.88 |
| 1 | 246k | 11, 2, 6 | 0.20 | 90.99 | 0.78 | 62.26 | 6.84 | 3.19 |
| 2 | 0 | 0, 1, 19 | 0.30 | 90.69 | 0.78 | 53.12 | 2.54 | 1.47 |
| 2 | 6k | 8, 0, 6 | 0.99 | 76.24 | 0.15 | 77.10 | 2.54 | 1.47 |
| 2 | 30k | 9, 11, 18 | 0.20 | 91.09 | 0.78 | 50.20 | 4.30 | 1.47 |
| 2 | 60k | 0, 9, 17 | 0.30 | 90.69 | 0.78 | 54.54 | 7.23 | 3.68 |
| 2 | 120k | 9, 4, 6 | 0.20 | 91.19 | 0.78 | 55.96 | 6.25 | 4.90 |
| 2 | 150k | 19, 15, 3 | 0.30 | 90.79 | 0.73 | 55.62 | 7.62 | 1.96 |
| 2 | 176k | 6, 8, 2 | 0.20 | 91.09 | 0.73 | 57.67 | 7.03 | 4.41 |
| 2 | 178k | 6, 11, 17 | 0.30 | 90.69 | 0.73 | 54.88 | 6.25 | 5.88 |
| 2 | 180k | 6, 10, 13 | 0.30 | 90.89 | 0.73 | 57.13 | 10.55 | 2.70 |
| 2 | 210k | 8, 5, 10 | 0.20 | 91.09 | 0.73 | 56.35 | 5.08 | 2.70 |
| 2 | 240k | 0, 19, 8 | 0.00 | 97.23 | 0.05 | 99.32 | 2.34 | 1.47 |
| 2 | 242k | 17, 6, 16 | 0.20 | 91.39 | 0.78 | 58.98 | 3.91 | 2.21 |
| 2 | 246k | 11, 4, 3 | 0.20 | 90.89 | 0.78 | 57.57 | 8.40 | 4.66 |

The motion scores stayed close to zero even during the period devoted entirely to the two moving worlds. At 240k both banks missed every eligible ball. Seed 2 found almost no food. The large share of objects with no match argues against interpreting all those misses as small position errors.

![Two real worlds and printed text alongside forecasts](images/forecast.png)

## Does the model learn the next character?

We require the 180k score at +1 to beat both literal copying and the most frequent training character by at least two percentage points in each seed. The bigram reference uses the last true character and transitions counted across the training split. At longer horizons it averages over intervening letters. The two statistical controls have direct access to character IDs. The pixel model has to draw its answer. Each cell in the following table gives the percentage of 512 target characters matched at the indicated horizon.

| Text (%) | +1 | +2 | +4 | +8 | +16 | +32 |
|---|---:|---:|---:|---:|---:|---:|
| Copy | 0.78 | 0.20 | 2.34 | 2.73 | 5.27 | 5.47 |
| Always space | 15.23 | 15.43 | 15.62 | 15.04 | 15.23 | 14.45 |
| Bigram | 29.49 | 16.80 | 15.62 | 15.04 | 15.23 | 14.45 |
| 1 · 180k | 8.79 | 5.27 | 4.49 | 5.27 | 5.27 | 4.69 |
| 1 · 240k | 2.34 | 0.59 | 1.56 | 3.52 | 5.27 | 2.73 |
| 1 · 246k | 6.84 | 6.84 | 4.69 | 4.88 | 5.27 | 6.05 |
| 2 · 180k | 10.55 | 8.20 | 4.30 | 4.49 | 5.27 | 5.86 |
| 2 · 240k | 2.34 | 0.59 | 2.34 | 2.15 | 2.34 | 1.95 |
| 2 · 246k | 8.40 | 7.42 | 3.12 | 5.08 | 5.27 | 2.54 |

| Text +1 | All | Nonspace | Same page | Page reset | Excl. copy hits | Blank | Clear hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copy | 4/512 | 1/408 | 0/480 | 4/32 | 0/508 | 480 | — |
| Always space | 78/512 | 0/408 | 75/480 | 3/32 | 75/508 | 0 | — |
| Bigram | 151/512 | 82/408 | 142/480 | 9/32 | 148/508 | 0 | — |
| 1 · 180k | 45/512 | 15/408 | 41/480 | 4/32 | 41/508 | 26 | 12 |
| 1 · 240k | 12/512 | 5/408 | 8/480 | 4/32 | 8/508 | 385 | 12 |
| 1 · 246k | 35/512 | 13/408 | 31/480 | 4/32 | 31/508 | 73 | 11 |
| 2 · 180k | 54/512 | 11/408 | 50/480 | 4/32 | 50/508 | 51 | 13 |
| 2 · 240k | 12/512 | 6/408 | 8/480 | 4/32 | 8/508 | 402 | 11 |
| 2 · 246k | 43/512 | 19/408 | 40/480 | 3/32 | 40/508 | 31 | 11 |

The reader compares a 16 × 16 cell with 65 glyphs and blank paper. A tie counts as blank. Clear hits require the right symbol and root mean square error no greater than 20% of the ink to paper contrast over the cell. A space and a line break each have a visible mark. Nonspace excludes both. The copy uses the previous frame at the future cell, which can accidentally match across a page reset. The last two columns count cases out of all 512.

At 180k, excluding spaces and line breaks leaves only 15 and 11 correct predictions among 408 characters. The bigram control gets 82 of those 408. Even including whitespace, only 12 and 13 of the 512 guesses are both right and clearly drawn. Correctly reconstructing the provided symbols in vm-00219 did not carry over to predicting new ones.

## Motion at different horizons

Each entry is the percentage located within two pixels on the four open recordings, averaged equally across recordings. A match needs positive gain against the local background using a reference shape. Missing balls are excluded. The team receives the initial 24 real frames only. The eight predicted frames in each block are generated together. Four blocks reach +32 using the model's own codes.

| Seed | Tick | Ball +8 | +16 | +32 | Food +8 | +16 | +32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0.39 | 0.30 | 0.60 | 1.03 | 0.78 | 0.83 |
| 1 | 180k | 0.39 | 0.20 | 0.50 | 1.07 | 0.73 | 0.73 |
| 1 | 240k | 0.20 | 0.00 | 0.00 | 1.12 | 0.54 | 0.00 |
| 1 | 246k | 0.49 | 0.20 | 0.50 | 0.98 | 0.78 | 0.39 |
| 2 | 0 | 0.39 | 0.30 | 0.60 | 1.03 | 0.78 | 0.83 |
| 2 | 180k | 0.49 | 0.30 | 0.60 | 1.03 | 0.73 | 1.03 |
| 2 | 240k | 0.00 | 0.00 | 0.10 | 0.73 | 0.05 | 0.00 |
| 2 | 246k | 0.49 | 0.20 | 0.60 | 1.07 | 0.78 | 0.83 |

The +16 ball score briefly reached 0.79% and 0.99% at 6k. At 180k the two banks recovered only 2 and 3 of 1,010 eligible ball targets and 15 of 2,048 food targets each. The tables give equally weighted recording means while these counts pool all targets. The low motion scores leave little room to measure further declines.

## Do different teams specialize?

During 150k–180k we count which of the three incumbents has the lowest error before each swap. For each world we take the three most frequent winners, breaking ties by smaller ID. Wins and participation below are percentages for each of these three IDs in order. Participation counts the fraction of that world's updates in which the ID trained. It sums to 300% across all 20 IDs. The last two columns compare the first and second halves of that interval.

| Seed | Training world | Top IDs | Wins (%) | Participation (%) | 150k–165k | 165k–180k |
|---|---:|---:|---:|---:|---:|---:|
| 1 | Breakout | 2, 10, 0 | 8.00 / 7.17 / 7.00 | 18.24 / 15.80 / 17.62 | 2, 0, 5 | 10, 12, 19 |
| 1 | Discs | 14, 15, 3 | 10.17 / 10.17 / 8.17 | 19.34 / 27.70 / 21.26 | 15, 14, 1 | 3, 5, 14 |
| 1 | Text | 12, 9, 14 | 23.83 / 9.17 / 7.83 | 32.27 / 17.86 / 14.68 | 12, 14, 17 | 12, 9, 0 |
| 2 | Breakout | 19, 1, 16 | 7.50 / 7.17 / 7.17 | 16.18 / 25.06 / 18.96 | 1, 19, 9 | 16, 9, 18 |
| 2 | Discs | 9, 15, 12 | 8.83 / 8.17 / 7.83 | 19.50 / 27.03 / 18.08 | 12, 9, 4 | 8, 6, 9 |
| 2 | Text | 9, 11, 0 | 10.83 / 10.50 / 8.67 | 17.27 / 19.90 / 12.65 | 9, 0, 14 | 11, 13, 2 |

With weights frozen at 180k each team now forecasts all three worlds. A specialist team must beat both alternatives by at least two percentage points on its own world in both seeds. If the IDs are the same, the advantage is zero.

| Seed | Test | Breakout team | Discs team | Text team | Smallest own gap (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | Breakout | 0.20 | 0.20 | 0.20 | 0.00 |
| 1 | Discs | 0.78 | 0.78 | 0.73 | 0.00 |
| 1 | Text | 7.42 | 5.08 | 6.25 | -1.17 |
| 2 | Breakout | 0.30 | 0.30 | 0.30 | 0.00 |
| 2 | Discs | 0.73 | 0.73 | 0.78 | -0.05 |
| 2 | Text | 6.05 | 5.66 | 4.30 | -1.76 |

The identities vary by world. In seed 1, ID 12 led on Text in both halves of the final 30k and won 23.83% of its contests. Yet that seed's team chosen by text wins scored 6.25% on next characters, trailing the Breakout team at 7.42%. In seed 2 the Text team trailed both alternatives. Tied or nearly tied motion scores close to zero also make this a weak test of specialization.

![Seed 1 incumbents and a read-only challenger](images/activity.png)

### How often does the winner change?

The table compares successive pre-swap winners within each stage. It separates consecutive contests in the same world from contests on opposite sides of a world change. A changing winner does not necessarily imply a change in team membership. Replacements count actual changes in the three IDs.

| Seed | Stage | Active IDs | Winning IDs | Replacements | Best | Worst | Same world | World change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0–180k | 20 | 20 | 5909/10799 | 2231 | 3678 | 6189/10709 | 65/89 |
| 1 | 180k–240k | 20 | 20 | 1349/3600 | 218 | 1131 | 795/3570 | 5/29 |
| 1 | 240k–246k | 20 | 20 | 181/360 | 80 | 101 | 175/359 | — |
| 2 | 0–180k | 20 | 20 | 5846/10799 | 2403 | 3443 | 6439/10709 | 69/89 |
| 2 | 180k–240k | 20 | 20 | 1857/3600 | 675 | 1182 | 1932/3570 | 17/29 |
| 2 | 240k–246k | 20 | 20 | 211/360 | 91 | 120 | 240/359 | — |

During joint training all 20 IDs trained and won contests in each run. The winner often changed within the same world, in 6,189 and 6,439 of the 10,709 corresponding comparisons. It also changed at 65 and 69 of the 89 world switches. These are consecutive contest winners. The table separately counts replacements of a member of the team.

## What changed while Text was absent?

Keep the three 180k IDs and measure them again with their updated weights. The difference from 180k measures the effect of weight changes on that team. Then compare with the currently selected team at the same checkpoint. The two contributions add up to the total change before rounding. At 246k these changes include 6k ticks of renewed exposure to Text.

| Seed | Tick | Test | 180k (%) | Fixed IDs (%) | Selected (%) | Weights (pp) | Selection (pp) | Total (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240k | Breakout | 0.20 | 0.00 | 0.00 | -0.20 | 0.00 | -0.20 |
| 1 | 240k | Discs | 0.73 | 0.54 | 0.54 | -0.20 | 0.00 | -0.20 |
| 1 | 240k | Text | 8.79 | 2.54 | 2.34 | -6.25 | -0.20 | -6.45 |
| 1 | 246k | Breakout | 0.20 | 0.00 | 0.20 | -0.20 | 0.20 | 0.00 |
| 1 | 246k | Discs | 0.73 | 0.83 | 0.78 | 0.10 | -0.05 | 0.05 |
| 1 | 246k | Text | 8.79 | 6.84 | 6.84 | -1.95 | 0.00 | -1.95 |
| 2 | 240k | Breakout | 0.30 | 0.30 | 0.00 | 0.00 | -0.30 | -0.30 |
| 2 | 240k | Discs | 0.73 | 0.78 | 0.05 | 0.05 | -0.73 | -0.68 |
| 2 | 240k | Text | 10.55 | 4.69 | 2.34 | -5.86 | -2.34 | -8.20 |
| 2 | 246k | Breakout | 0.30 | 0.20 | 0.20 | -0.10 | 0.00 | -0.10 |
| 2 | 246k | Discs | 0.73 | 0.78 | 0.78 | 0.05 | 0.00 | 0.05 |
| 2 | 246k | Text | 10.55 | 6.84 | 8.40 | -3.71 | 1.56 | -2.15 |

Only the 240k comparison precedes renewed text exposure. To call a decline we first require acquisition at 180k, then a loss of at least two percentage points by 240k in both seeds. The counts below compare the exact same +1 character targets to 180k. Lost and gained refer to individually correct cells.

| Seed | Tick | Team | Correct at 180k | Kept | Lost | Gained | Correct now |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240k | original | 45 | 12 | 33 | 1 | 13 |
| 1 | 240k | selected | 45 | 12 | 33 | 0 | 12 |
| 1 | 246k | original | 45 | 23 | 22 | 12 | 35 |
| 1 | 246k | selected | 45 | 29 | 16 | 6 | 35 |
| 2 | 240k | original | 54 | 18 | 36 | 6 | 24 |
| 2 | 240k | selected | 54 | 12 | 42 | 0 | 12 |
| 2 | 246k | original | 54 | 23 | 31 | 12 | 35 |
| 2 | 246k | selected | 54 | 28 | 26 | 15 | 43 |

The original teams lost 6.25 and 5.86 percentage points on Text by 240k. Switching to the deployed team at that checkpoint cost a further 0.20 and 2.34 points. The visual weights never changed, so this particular drop cannot come from encoder or decoder drift. The original IDs also continued learning during withdrawal. The two checkpoints by themselves cannot distinguish interference with stored knowledge from a change in the tendency to draw any symbol.

That distinction matters here. After withdrawal the number of predictions classified as blank rose from 26 to 385 in seed 1 and from 51 to 402 in seed 2. The numbers of clearly drawn correct characters went from 12 to 12 and from 13 to 11. All 12 correct predictions in each deployed team at 240k had also been correct at 180k. The sharp drop in nearest-template matches thus coincided with a return to predictions mostly closer to blank paper than to any symbol. With only 11 clear hits in each run at 246k, even the partial rebound is weak evidence of useful text prediction.

## Method

Each seed reuses the [Cold algorithm](../00218-challenge/README.md) and initial predictor draws. All 20 six-layer Transformers have 2,699,200 parameters apiece. The vision system has 1,414,148 frozen parameters. Its four-frame clips each give 16 vectors of 64 values. Six clips of observed history yield two jointly predicted clips. For an ensemble prediction, the mean predicted change is added to the last observed code.

The three incumbents each take a private AdamW update at 0.00003 with no weight decay for every newly completed 32-frame window, starting afresh with observation history at each 500-tick cut. The team survives the cut. No replay. At calibration the first training target breaks no ties since the output projections all start at zero. The tie rule selects 0, 1 and 19. After calibration an outsider predicts every 16 ticks within an episode. All four predictions are issued before the eight target frames arrive. After seeing the target the outgoing trio learns. If the challenger's pixel error beats all incumbents it replaces the best, or if worse than all it replaces the worst. Otherwise the incumbents stay. The challenger never learns from the contest window.

The two banks read the first 90k frames of each respective moving world from the vm-00196 streams and 66k printed training characters starting at offsets 0 and 200,000. These ranges avoid the visual training slices. We regenerated motion frames locally and checked them byte for byte against the archived inputs. Each seed has 246k ticks, with 230,748 complete windows and 14,759 contests after calibration. Text is absent between 180k and 240k. Observations may span a page turn. No episode spans a change of world.

The four open recordings are 1001 and 3001–3003. Each provides 256 motion starts per world plus eight text starts from each of 16 held-out passages. Text positions cover all page phases equally. Repeated tests use the same targets, so neighboring checkpoints and related samples are dependent. The final test set stayed closed. This is a two-seed pilot.

## Reproduction

With the archived vision checkpoint and corpus from vm-00219, motion inputs from vm-00196 and open exam references from vm-00186, run from this directory. The Makefile lists the input locations and Python environments. Use a fresh output directory.

```sh
export OUT="$(mktemp -d)"
make test prepare
make -j2 parity
make -j2 run
make -j2 score
make tables check media
make -j2 verify
```

A session interruption stopped the first training jobs after 19k and 24k logged ticks respectively. Both jobs restarted from initialization. The completed runs matched every earlier metric row except elapsed time and both available checkpoints per seed byte for byte. The first GPU scoring invocation encountered an unavailable plotting import before generating results. The evaluator now reads the same exam registrations directly, with no plotting dependency. All reported forecasts used that version.

The [training audit](../dev/pages_audit.py) checks initial hashes, the visual weights, every contest decision, selected IDs, optimizer clocks and input prefixes. It recomputes the calibration errors and pixel scores for every 500th contest. A [separate scorer](../dev/pages_check.py) reads saved predictions and checks motion, text, baseline and retention scores. The videos illustrate seed 1. The activity movie spans the changes at 176k, 178k, 180k and 240k.

A clean export of `exp/vm-00220` matched the recorded source and configuration hashes, passed all 92 tests and reproduced all 26 forecast checkpoints. Training traces, model choices, object detections, glyph matches, summary tables, both figures and both videos passed the independent checks. The two full training runs were not repeated during tag verification.

## Next

Establish acquisition before another withdrawal test. A single predictor on the same stream would help separate difficulty learning from pixels from the effect of dividing updates among 20 predictors. Keep exact, clear and non-whitespace scores together. A useful forgetting comparison needs a skill that first exceeds a meaningful baseline.
