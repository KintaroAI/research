# vm-00276 · Does the advantage survive fresh visual cues?

**Complete · 2026-12-21.** Source `exp/vm-00276` · [Plan](../tasks/00291-draws.md) · [Previous experiment](../00275-three/README.md) · [Makefile](Makefile)

**Keep the four-win rule as the default for the long stream.** Across 512 fresh visual cue draws the three-win shortcut saved 13.6 letters on average out of 520,128. It beat Four on 300 draws (58.6%), tied on 46 and lost on 166. We set a 75% win rate in advance to justify a change. On the held-out test with frequent rule changes, the two-win shortcut made the fewest individual letter errors on every draw, with both clean and misleading feedback.

[Watch the 52-second video](/home/user/data/research/visual-motor-agent/exp_00276/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00276/images/accuracy.png) · [All draws](/home/user/data/research/visual-motor-agent/exp_00276/draws.json) · [Summary](/home/user/data/research/visual-motor-agent/exp_00276/summary.json)

The video starts with two examples from the original run and then shows the 512 fresh draws. The original draw saved 32 letters. It is excluded from every estimate below.

![Distribution of letter savings, the effect of false switches and the comparison on two schedules](images/accuracy.png)

## What changed between draws

Two prediction paths give opposite answers to the same letter sequence under rules R and N. After each forecast the controller compares its error with the alternative. If the active path exceeds the error threshold and the alternative does better, the challenger wins. A switch takes effect on the next forecast for that opening.

- **Four** requires four consecutive wins for the same opening.
- **Two** and **Three** can switch on the second or third win respectively if a peripheral visual cue supports every win up to that point. Otherwise they wait for four wins.
- **Shuffled Three** uses Three with the same strips randomly reassigned among the R/N examples after calibration. The held-out set has its own shuffle.

We drew new 64 × 2 pixel strips and permutations for each seed from 1 to 512. A strip is 75% likely to favor the correct path on R/N. The controller relearned which side favored each path from its low-error predictions during the first 6,000 clean examples. All draws learned the correct direction. We paired the visual observations across policies and used separate random streams for training and held-out cues.

The content, feedback, training order and predictor initialization were fixed at seed 1 from [vm-00275](../00275-three/README.md). The new seeds measure variation in the visual signal on one history. The underlying world and trained weights each have one realization.

## Long stream

Of the 63,000 examples, 32,508 after calibration were R/N forecasts. There were 11 genuine changes and 130 bursts of misleading feedback, half doubles and half triples. A burst showed the opposite answer while the rule stayed fixed. We scored all 16 letters at future frame seven against the true rule, including recovery after each burst.

Each entry gives the mean across draws. Brackets show the empirical 5th and 95th percentiles. Delay counts rendered frames through the decision at a genuine change. Time on the wrong path also includes false switches and recovery.

| Policy | Delay in frames | False switches | Letter errors | Frames on wrong path | Wins / ties / losses vs Four |
|---|---:|---:|---:|---:|---:|
| Four | 165.1 | 0 | 706 | 1,816 | — |
| Two | 119.2 | 8.21 | 951.9 [706, 1,234] | 2,426 [1,808, 3,140] | 22 / 10 / 480 |
| Three | 147.9 | 1.05 | 692.4 [610, 818] | 1,776 [1,548, 2,084] | 300 / 46 / 166 |
| Shuffled Three | 159.1 | 7.34 | 1,136.0 [882, 1,410] | 2,887 [2,244, 3,604] | 0 / 0 / 512 |

Three saved 4.59 wrong forecasts at real changes and lost 3.74 during false switches and recovery, leaving a net saving of **0.85 forecasts**. The three-win shortcut took 100 frames or less on 201 of 5,632 genuine changes across draws. We used 100 frames as a reference only.

The mean paired saving was 13.59 letters with a Monte Carlo standard error of 2.84. Subtracting twice that error leaves 7.91 letters, above the planned zero threshold. The middle 90% of individual draws ranged from losing 112 letters to saving 96. The mean saving is small enough to be easily reversed in a single run. Three beat Two on 497 draws and Shuffled Three on all 512.

### What a false switch costs

Three can be fooled by a triple if all three strips also favor the wrong path. This happens with probability 1/64 per triple given independent cues and accurate paths. There are 65 opportunities. Recovery costs three or four forecasts, while each accelerated genuine change saves only one.

| False switches by Three | Draws | Three wins | Ties | Four wins | Mean letters saved by Three |
|---|---:|---:|---:|---:|---:|
| 0 | 176 | 176 | 0 | 0 | +73.0 |
| 1 | 191 | 120 | 43 | 28 | +18.8 |
| 2 | 103 | 4 | 3 | 96 | −41.3 |
| 3 or more | 42 | 0 | 0 | 42 | −124.2 |

All draws saved at least one forecast at a genuine change. With exactly one false switch the benefit disappeared in 71 of 191 draws. With at least two false switches, Three won only 4 of 145 draws.

## Frequent changes at the final checkpoint

We froze the 63k predictor. Each test restarted from that draw's final controller state, including its last N choice. The open test had 48 genuine changes and 3,072 R/N forecasts (49,152 letters). The burst version included 12 doubles and eight triples. The schedules differ in content, duration, training and the ratio of misleading bursts to real changes, so these results alone cannot isolate the effect of switch frequency.

| Feedback | Policy | Delay in frames | False switches | Letter errors | Frames on wrong path |
|---|---|---:|---:|---:|---:|
| Clean | Four | 210.7 | 0 | 3,072 | 10,112 |
| Clean | Two | 152.1 | 0 | 2,215.6 [2,048, 2,400] | 7,300 [6,680, 7,936] |
| Clean | Three | 188.9 | 0 | 2,754.2 [2,672, 2,832] | 9,067 [8,748, 9,360] |
| Clean | Shuffled Three | 204.1 | 0 | 2,975.3 [2,912, 3,040] | 9,796 [9,560, 9,996] |
| Bursts | Four | 210.7 | 0 | 3,072 | 10,112 |
| Bursts | Two | 152.1 | 1.25 | 2,280.9 [2,080, 2,496] | 7,523 [6,840, 8,296] |
| Bursts | Three | 188.9 | 0.15 | 2,763.2 [2,672, 2,864] | 9,098 [8,764, 9,408] |
| Bursts | Shuffled Three | 204.1 | 1.04 | 3,040.1 [2,928, 3,168] | 10,015 [9,656, 10,464] |

Two saved 482.3 letters on average against Three with bursts. Its 53.52 forecasts saved at genuine changes relative to Four easily covered 4.08 wrong forecasts during false switches and recovery. On the long stream Two saved 12.30 and lost 27.67.

Joint accuracy requires all six answers for a cell across both cue orders of R, N and the separate rule S. There are 12,288 such cells. A switch after three misses saves the fourth answer, but the third miss has already lost joint credit for that pair. The table gives mean percentages and counts out of 512 draws at the two thresholds. The delay columns refer to the length of the distraction in the input.

| Feedback | Policy | Joint % | 48 frames % | 64 frames % | Joint ≥95% | Both delays ≥90% |
|---|---|---:|---:|---:|---:|---:|
| Clean | Four | 93.750 | 93.750 | 93.750 | 0 | 512 |
| Clean | Two | 94.715 | 94.699 | 94.693 | 88 | 512 |
| Clean | Three | 93.750 | 93.750 | 93.750 | 0 | 512 |
| Clean | Shuffled Three | 93.750 | 93.750 | 93.750 | 0 | 512 |
| Bursts | Four | 93.750 | 93.750 | 93.750 | 0 | 512 |
| Bursts | Two | 94.371 | 94.154 | 94.398 | 32 | 511 |
| Bursts | Three | 93.700 | 93.596 | 93.750 | 0 | 510 |
| Bursts | Shuffled Three | 93.388 | 92.702 | 93.750 | 0 | 473 |

## Why we could reuse predictions

We reran Four on the RTX 3090 from vm-00266 Budget and recorded both paths' predictions before each update. Every checkpoint, optimizer state, training trace, original chosen forecast and controller archive matched vm-00275. For every one of the 59,484 matched examples, both possible choices gave the same training assignment. Recruitment on unmatched examples depends only on frozen predictions. Consequently each controller gives the learners the same examples in the same order and four-example batches. Every replay also checked its actual assignment as it ran.

The historical cue draw reproduced the saved paths and scores of vm-00274 and vm-00275. A separate calculation checked all 161,529,856 route entries. It reconstructed the scored R/N choices from the changes, bursts and cues, checked the costs against the recorded candidates and verified all remaining choices against the archived Four path. All 3,328 familiar A/D/O/Discs test histories retained their original forecasts. The closed exam stayed unopened.

This isolates switching in a system with two already accurate predictors. The strip is synthetic and supplied separately to the controller. The model still needs a way to discover useful cues in natural inputs. The test gives no evidence that a change to switching alone improves retention during learning.

## Reproduction

[Strip generator](../dev/band_data.py) · [Controller](../dev/band_model.py) · [Recording](../dev/draws_record.py) · [Training](../dev/confirm_train.py) · [Evaluation](../dev/confirm_eval.py) · [Credit checks](../dev/draws_inputs.py) · [Replay](../dev/draws_run.py) · [Statistics](../dev/draws_stats.py) · [Audit](../dev/draws_check.py) · [Media](../dev/draws_media.py)

Use the project's two Python environments, an RTX 3090, 10 GiB of local scratch space and the archived results of vm-00222, vm-00263, vm-00266, vm-00271, vm-00274 and vm-00275. Run from this directory. The Makefile uses 24 CPU workers for the draws. Set WORKERS to change the count.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00276` passed 120 tests. The cached inputs, every model and optimizer checkpoint, training traces, both forecast candidates, all 512 paired draws, route histories, scores, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Test one controller that estimates how often apparent changes persist. After a challenger wins twice, keep counting how often it also wins the next two comparisons, even if the controller already switched. Use only completed past streaks for that opening. Enable the two-win shortcut when recent changes usually persist and fall back to four wins otherwise. Compare it against both fixed policies on a single stream that alternates stable and rapidly changing periods without signaling the boundaries.
