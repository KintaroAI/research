# vm-00259 · Can one stored episode replace two?

**Complete · 2026-12-21.** Source `exp/vm-00259` · [Plan](../tasks/00274-half-replay.md) · [Training](../dev/revisit_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/half_replay_scores.py) · [Audit](../dev/half_replay_check.py) · [Restart check](../dev/half_replay_verify.py) · [Makefile](Makefile)

**One stored episode every 40,000 letter ticks preserved motion prediction. It narrowly missed the target for replacing two episodes.** After a million letter ticks, food accuracy was 57.42% with one episode, 59.52% with two and 28.37% without replay. All three finished near 89.3% on letters.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00259/comparison.html) · [Watch predictions](/home/user/data/research/visual-motor-agent/exp_00259/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00259/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00259/summary.json)

![Motion and letter accuracy over one million letter ticks for all three schedules](images/accuracy.png)

## Why this matters

An agent returning to a familiar situation should be able to use what it learned there on its first prediction. We tested whether a single shared Transformer can still predict motion after a long stretch of practice on a different visual task. Its most recent 24 frames were enough to show the discs moving. The question was whether the model still knew how to extrapolate that motion eight ticks ahead.

The [previous experiment](../00258-no-replay/README.md) found that the model lost much of this skill without replay. [Two stored episodes](../00257-recovery/README.md) every 40,000 letter ticks preserved it. Replaying old observations costs extra updates. We tried keeping only the first episode of each pair.

## One million letter ticks

All three runs started at 55.91% on food and 88.09% on letters. We froze each predictor for evaluation immediately **before** the next reminder. By the last reading, the replay runs had received 24 reminders and then trained on letters for another 40,000 ticks.

| Replay per visit | Stored ticks so far | Food % | Food hits | Original food hits kept | Letters % | Letter hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 28.37 | 581 | 496 | 89.28 | 12,799 |
| 500 ticks | 12,000 | 57.42 | 1,176 | 941 | 89.32 | 12,805 |
| 1,000 ticks | 24,000 | 59.52 | 1,219 | 967 | 89.26 | 12,796 |

A food hit means the forecast placed the center of a moving food disc within two pixels of its true position at +8. Of the 2,048 targets, the starting model got 1,145 right. We counted how many of those same targets each model still got right. Letter accuracy counts 14,336 exact glyphs at +7.

One episode gave 595 more correct food predictions than no replay. Two gave 638 more. This means half the replay updates delivered 93.3% of the observed gain in food accuracy. The second episode added 43 net hits. The three letter scores spanned only nine correct cells.

## Did one episode meet the requirements?

The [plan](../tasks/00274-half-replay.md) set four checks before training. The minima exclude the starting model and include all 25 readings. The early and late means cover 240k–400k and 840k–1M letter ticks, respectively. Each contains five readings. Differences use unrounded scores.

| Replay per visit | Min food % | Min letters % | Early food % | Late food % | Late minus early (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 28.37 | 87.69 | 51.46 | 32.43 | -19.02 |
| 500 ticks | 55.57 | 87.64 | 59.13 | 56.99 | -2.14 |
| 1,000 ticks | 56.93 | 87.63 | 60.73 | 58.73 | -2.00 |

The next table gives the 500-tick result minus each alternative in percentage points.

| Comparison | Food at 1M | Late mean food | Letters at 1M |
| --- | ---: | ---: | ---: |
| 500 vs none | +29.05 | +24.56 | +0.04 |
| 500 vs 1,000 | -2.10 | -1.74 | +0.06 |

1. **Protected both skills? Yes.** Food must stay at or above 45.91% and letters at or above 83.09%, using the exact starting scores minus ten and five points, respectively.
2. **Sustained motion accuracy? Yes.** The late food mean may fall at most five points below the early mean.
3. **Useful gain over no replay? Yes.** Food must gain at least five points at the endpoint and in the late mean. Letters may lose at most five points at the endpoint.
4. **Close enough to two episodes? No.** A deficit of at most two points is acceptable on each of the three measures above. Higher scores also pass.

The 500-tick schedule passed the first three checks. Neither skill crossed its retention floor. The first observed food lead of at least five points over no replay came at 280,000 letter ticks, with a 6.84-point gap. The lowest food score was 55.57% at 960,000, close to the starting 55.91%.

The only miss was the final food gap of 2.10 points. With 2,048 targets, a two-point allowance permits at most 40 fewer correct predictions. We observed 43. Three more hits would have changed the verdict. The final five readings averaged 1.74 points below two episodes, inside the margin. One training seed and one choice of stored episodes leave that small difference uncertain.

## Did the predictors succeed on the same examples?

Each row compares one episode against the indicated alternative. The four outcome columns partition the targets.

| Task and alternative | Both correct | 500 only | Alternative only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Food vs none | 494 | 682 | 87 | 785 |
| Food vs 1,000 | 1,075 | 101 | 144 | 728 |
| Letters vs none | 12,785 | 20 | 14 | 1,517 |
| Letters vs 1,000 | 12,792 | 13 | 4 | 1,527 |

Each recording contributes 512 food targets. The same trained predictor was used on all four recordings for each schedule.

| Recording | Start hits | None | 500 ticks | 1,000 ticks |
| --- | ---: | ---: | ---: | ---: |
| 1001 | 282 | 140 | 302 | 313 |
| 3001 | 270 | 144 | 289 | 292 |
| 3002 | 294 | 148 | 293 | 304 |
| 3003 | 299 | 149 | 292 | 310 |

All four recordings put one episode ahead of none and behind two. One episode preserved 941 of the 1,145 original hits. The two replay schedules also differed on individual targets. One episode succeeded alone on 101 and two episodes succeeded alone on 144.

![Matched forecast examples at one million letter ticks](images/forecast.png)

## All readings

Time counts letter ticks only. The first 40,000 ticks are identical across schedules. The column headings give the number of replay ticks per reminder. All values are percentages.

| Letter ticks | Food, none | Food, 500 | Food, 1,000 | Letters, none | Letters, 500 | Letters, 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 55.91 | 55.91 | 55.91 | 88.09 | 88.09 | 88.09 |
| 40,000 | 56.93 | 56.93 | 56.93 | 87.90 | 87.90 | 87.90 |
| 80,000 | 56.69 | 58.15 | 59.38 | 87.69 | 87.64 | 87.63 |
| 120,000 | 55.86 | 57.37 | 60.84 | 88.02 | 88.09 | 88.09 |
| 160,000 | 55.86 | 59.33 | 60.50 | 88.40 | 88.39 | 88.37 |
| 200,000 | 55.08 | 57.47 | 60.40 | 88.09 | 88.09 | 88.07 |
| 240,000 | 54.35 | 58.35 | 60.11 | 88.01 | 88.00 | 87.97 |
| 280,000 | 52.73 | 59.57 | 61.28 | 87.78 | 87.81 | 87.79 |
| 320,000 | 51.42 | 58.84 | 60.94 | 88.02 | 87.97 | 87.95 |
| 360,000 | 49.66 | 59.52 | 61.52 | 88.71 | 88.48 | 88.43 |
| 400,000 | 49.12 | 59.38 | 59.81 | 89.01 | 88.86 | 88.81 |
| 440,000 | 47.71 | 57.67 | 58.59 | 89.25 | 88.99 | 88.97 |
| 480,000 | 46.97 | 56.20 | 58.89 | 88.94 | 88.83 | 88.83 |
| 520,000 | 45.61 | 56.79 | 58.59 | 89.13 | 89.06 | 89.08 |
| 560,000 | 44.63 | 57.23 | 57.81 | 88.60 | 88.62 | 88.62 |
| 600,000 | 43.60 | 57.03 | 58.74 | 88.99 | 88.92 | 88.90 |
| 640,000 | 42.72 | 57.96 | 58.35 | 89.23 | 89.19 | 89.20 |
| 680,000 | 42.19 | 58.06 | 60.50 | 89.09 | 89.01 | 88.98 |
| 720,000 | 41.02 | 58.01 | 58.79 | 89.22 | 89.24 | 89.26 |
| 760,000 | 39.75 | 57.47 | 58.30 | 89.29 | 89.26 | 89.23 |
| 800,000 | 37.35 | 56.88 | 58.64 | 89.41 | 89.43 | 89.45 |
| 840,000 | 36.43 | 57.23 | 58.54 | 89.22 | 89.22 | 89.24 |
| 880,000 | 34.77 | 58.01 | 59.91 | 89.45 | 89.41 | 89.36 |
| 920,000 | 32.23 | 56.74 | 58.40 | 88.80 | 88.81 | 88.83 |
| 960,000 | 30.37 | 55.57 | 57.28 | 88.99 | 89.05 | 89.13 |
| 1,000,000 | 28.37 | 57.42 | 59.52 | 89.28 | 89.32 | 89.26 |

## Method and limits

The [shared starting model](../00241-discs/README.md) had already practiced both tasks for 960,000 ticks in total. We kept its weights, AdamW moments and step 900,480. All three runs used seed 1, an RTX 4090, ordinary AdamW at 0.0000075, zero weight decay, a six-layer Transformer and the [frozen encoder and decoder](../00222-duration/README.md). The predictor sees 24 grayscale 64 × 64 frames and jointly forecasts eight. It takes one step on each complete 32-frame window within an episode, using latent and pixel mean squared errors. It gets no world label.

The letter task shifts all 16 glyphs one place to the right in reading order every seven ticks. Each model saw the same 2,000 letter episodes, numbered 1920 through 3919. For our new run, HalfReplay, each of the 24 stored Discs episodes added 469 optimizer updates. That gave 11,256 extra updates on top of 938,000 letter updates, an increase of 1.2%. The ending step was 1,849,736. The comparison holds letter exposure fixed. It changes total computation and the number of distinct old examples.

We matched the initial weights, optimizer state and first 40,000 ticks to both controls. We checked the losses through the first shared replay episode, the ordering of all 2,024 episodes and the forecasts before replay. The open recordings were 1001, 3001, 3002 and 3003. We left the final exam closed.

This tests retention of two familiar skills in one training history. The checkpoints are correlated. The two-point margin is a practical choice. The [third-rule experiment](../00253-rehearse/README.md) shows why learning a conflicting new rule deserves a separate test. The model here only watches. Action selection and prediction over longer stretches remain open.

## Reproduction

Use the project CPU and GPU Python environments, the archived parent results and the RTX 4090. From this directory run the following commands with a fresh output location.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make restart verify
```

The older [visit verifier](../dev/revisit_verify.py) assumed a reminder always comprised two episodes. A regression test caught this during training. We corrected the verifier and its test after the run. The training code stayed unchanged. The original file list is archived in `src/pre-training.sha256`. The two verification files are tracked separately in `src/SHA256POST` alongside the new checks.

The CPU audit checks the trajectory and recounts the predictions. The GPU checks restore every nonterminal checkpoint, repeat the recorded updates at the reminder boundaries and regenerate the open forecasts from the saved weights.

A clean export of `exp/vm-00259` matched the recorded source hashes and passed 319 tests. Verification reused the recorded trajectory. We restarted the first letter episode, then each of the 24 stored episodes and the first letter episode after each reminder. Both loss terms matched exactly on all 22,981 sampled updates. The tagged code reproduced every archived forecast, score, chart, video and gallery, and passed the independent CPU audit.

## Next

For the narrow question of whether one episode can replace two, repeat with the second episode from each pair. For the broader goal of continual learning, prioritize the harder test from [vm-00253](../00253-rehearse/README.md). Give quarter-rate AdamW one old shift update per eight new substitution updates, compare with the existing one per sixteen, and check both skills from the first 500 ticks onward. Keeping motion while practicing familiar shifts leaves open whether the predictor can learn a conflicting rule and still use the old one immediately.
