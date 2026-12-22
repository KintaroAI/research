# vm-00365 · Which mattered more on return, optimizer history or learning rate?

**Complete · 2026-12-22.** Source `exp/vm-00365` · [Plan](../tasks/00380-ratepair.md) · [Training](../dev/ratepair_train.py) · [Scoring](../dev/ratepair_eval.py) · [Audit](../dev/ratepair_check.py) · [Video](../dev/ratepair_media.py) · [Makefile](Makefile)

**Keep one optimizer history for now.** On this seven-world stream, applying the smaller learning rate on more returns raised mean live Breakout paddle accuracy by **3.46 percentage points** while keeping up to five histories. At those same rates, keeping five histories instead of one changed accuracy by **−0.29 points**. The extra memory did not earn the three-point gain we required.

[Watch the 52-second forecast comparison](/home/user/data/research/visual-motor-agent/exp_00365/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00365/summary.json)

![Paddle accuracy across all twelve visits, with live and confirmed results for each policy](images/accuracy.png)

[New visit scores](/home/user/data/research/visual-motor-agent/exp_00365/visits.json) · [Baseline visits](/home/user/data/research/visual-motor-agent/exp_00364/visits.json) · [Previous experiment](../00364-sevenback/README.md)

## The test

In vm-00364, saving more AdamW histories also gave returning specialists more updates at the full learning rate. We added one run, **Matched**, to separate the two changes. All three policies kept the learned weights of all five specialists. An optimizer history holds the moving averages of gradients and squared gradients, plus the step counter used to correct their initial bias. Losing that history leaves the learned weights intact.

| Policy | Peak histories | Quarter-rate updates | Full-rate updates | Cold starts | Evictions | Peak private bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One | 1 | 30,116 | 1,365 | 54 | 45 | 573,696 |
| Matched | 5 | 30,116 | 1,365 | 5 | 0 | 1,079,552 |
| Keep | 5 | 3,135 | 28,346 | 5 | 0 | 1,079,552 |

One and Matched used 0.00030 if the specialist starting an update run was the last to confirm work, otherwise 0.000075. Keep used 0.00030 whenever it had a saved history for that specialist. Each held its rate until the writer changed. All started with one history and the same G run in progress. Matched used its own record of prior confirmations to set the rate. We checked it against One after training.

The first rate difference between Matched and Keep came at tick 3,365 for G and 4,292 for Breakout. In Matched, 26,981 quarter-rate updates occurred in runs that started with a saved history. **All 5,728 permanent Breakout updates** in Matched and One used this lower rate. Keep made 1,888 permanent updates at the lower rate and 3,840 at the full rate.

The budget was 634,624 bytes for specialist vectors, saved moment pairs, visual keys and two delayed key sums. Four more pairs of moments cost 505,856 bytes. These figures exclude shared weights, vision, temporary copies, metadata and experiment recordings.

## Paddle predictions

The primary measure gives each of the 12 Breakout visits one vote. Live weights include provisional updates. Confirmed weights are the ones that survive a switch. The test asks whether the predicted paddle is within two pixels of its true position eight frames ahead on 1,024 histories. All entries are percentages except changes and differences, which are in percentage points. We subtract before rounding.

| Paddle | One | Matched | Keep | Matched − One | Matched − Keep |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entry, both views | 80.27 | 80.04 | 74.96 | -0.23 | +5.08 |
| 384 ticks, live | 80.45 | 80.51 | 78.75 | +0.06 | +1.76 |
| 384 ticks, confirmed | 80.04 | 80.20 | 77.13 | +0.16 | +3.07 |
| **Exit, live** | 80.12 | 79.83 | 76.37 | -0.29 | +3.46 |
| Exit, confirmed | 79.99 | 79.75 | 74.45 | -0.24 | +5.30 |
| Exit minus entry, live | -0.15 | -0.21 | 1.41 | -0.07 | -1.62 |
| Exit minus entry, confirmed | -0.28 | -0.28 | -0.50 | -0.01 | +0.22 |

The 384-tick means cover the five visits longer than 384 ticks. Matched beat Keep at ten live exits and tied twice. Against One it won twice, tied twice and lost eight times.

**The main difference was what became permanent during each visit.** Matched already led Keep by 5.08 points on entry. Keep gained more during visits on average, but its live exits averaged 1.91 points above its confirmed exits. For Matched that gap was only 0.07 points. Across all 33 returns, each Breakout specialist started with exactly the weights it confirmed by the previous exit. Intervening worlds left those weights unchanged.

### What the live score missed

| Tick | One live | One confirmed | Matched live | Matched confirmed | Keep live | Keep confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 81.64 | 81.64 | 81.64 | 81.64 | 81.64 | 81.64 |
| 3,305 | 81.84 | 80.76 | 81.84 | 80.76 | 81.84 | 80.76 |
| 5,513 | 77.34 | 78.12 | 77.25 | 78.12 | 70.80 | 70.21 |
| 18,930 | 78.91 | 79.79 | 77.54 | 79.00 | 69.73 | 73.05 |
| 30,775 | 79.88 | 78.42 | 79.39 | 78.03 | 79.39 | 68.36 |
| 30,935 | 78.42 | 78.42 | 78.03 | 78.03 | 68.36 | 68.36 |
| 30,999 | 79.49 | 78.42 | 78.61 | 78.03 | 72.95 | 68.36 |
| 33,527 | 78.42 | 78.42 | 78.03 | 78.03 | 68.36 | 68.36 |
| 33,719 | 78.22 | 78.71 | 77.83 | 78.03 | 76.95 | 73.63 |
| 43,895 | 76.66 | 77.25 | 77.34 | 77.93 | 71.68 | 67.38 |
| 44,535 | 80.66 | 81.35 | 81.15 | 81.25 | 77.93 | 77.83 |
| 48,000 | 78.32 | 78.32 | 78.22 | 78.22 | 75.59 | 75.59 |

- At 18,930 Keep dipped below 70% live. This was the only early miss.
- At 30,775, after 11,461 ticks away and 384 back in Breakout, Matched and Keep both scored **79.39% live**. Their confirmed predictions differed by 99 correct positions, 799 versus 700. The weaker predictor in Keep survived the next 64-tick visit. Its 68.36% accounts for 10 live and 12 confirmed misses through 33,527. These readings repeat one state. By 33,719 both views had recovered.
- At 43,895 a different confirmed predictor in Keep scored 690/1,024 (67.38%). By the end of that visit at 44,535 it had recovered. No other threshold failures occurred. Checking only the final tick would have missed the entire problem.

## Other skills and safety

Minimum scores over the 71 scheduled checks from 24,000 through 48,000 follow. Each cell takes its own minimum. Both lower-rate policies passed all nine floors in both views at **all 130 checks**, including the earlier ones. Letter pairs require both answers correct where the rules disagree, given separate histories that end on the same board. We score the seventh future frame for letters and the eighth for motion.

| Minimum % | Floor | One live | One confirmed | Matched live | Matched confirmed | Keep live | Keep confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A+D | 60 | 86.20 | 86.20 | 86.20 | 86.20 | 86.10 | 86.10 |
| D+F | 60 | 85.86 | 85.79 | 85.86 | 85.86 | 85.86 | 85.83 |
| D+G | 60 | 87.31 | 87.31 | 87.31 | 87.31 | 87.09 | 87.09 |
| F+G | 60 | 87.11 | 86.90 | 87.05 | 86.90 | 86.64 | 86.63 |
| D | 80 | 89.14 | 89.14 | 89.12 | 89.12 | 88.71 | 88.71 |
| E | 80 | 88.59 | 88.71 | 88.60 | 88.72 | 88.31 | 88.07 |
| G | 80 | 89.56 | 89.53 | 89.57 | 89.50 | 89.77 | 89.71 |
| Discs food | 45 | 55.91 | 55.91 | 55.91 | 55.91 | 55.91 | 55.91 |
| Breakout paddle | 70 | 76.66 | 77.25 | 77.34 | 77.93 | 68.36 | 67.38 |

The following means refer to the 12 live exits for each letter specialist. D and G use paired D+G, F uses D+F and E uses its own accuracy.

| Visit | One | Matched | Keep | Matched − One | Matched − Keep |
| --- | ---: | ---: | ---: | ---: | ---: |
| D | 87.77 | 87.74 | 87.71 | -0.04 | +0.02 |
| E | 89.05 | 89.06 | 89.00 | +0.01 | +0.06 |
| F | 86.07 | 86.06 | 86.02 | -0.01 | +0.05 |
| G | 87.96 | 87.95 | 87.88 | −0.003 | +0.07 |

The largest absolute difference between Matched and either baseline across letter means at 384 ticks or exit, live or confirmed, was 0.19 points. At 48k the live D+F+G scores were 87.03% for One, 87.02% for Matched and 87.00% for Keep. All three predicted Discs poison at 61.62%. **Ball prediction remains unsolved.** Final hits out of 1,005 were two, two and one respectively.

## What changed permanently

We resumed [vm-00363 Trade](../00363-seventh/README.md) with its real 31-frame prefix, tentative updates and routing state. Seed 379 provided 84 visits of 64 to 1,994 ticks. A and Discs shared the fixed reference. Breakout and four letter rules each had 15,808 adjustable values around a single frozen Transformer. The shared vision model stayed frozen.

We reused the verified vm-00364 frames and visual routing decisions, which depend only on observations and the frozen reference. All policies used the same completed 24-to-8 windows once, without replay or switch labels. This isolates the optimizer under fixed assignments. It does not test whether changes in a learned router would amplify the difference.

- Each policy made 31,481 updates. Of these, 28,640 became permanent, 2,803 rolled back and 38 remained provisional. Each of the five specialists kept 5,728. Of 57 provisional G updates made before the run, 32 were confirmed at tick 7 and 25 discarded. They are outside the new totals.
- The router refused 4,195 observations. All 699 updates spanning switches rolled back. No incorrect or mixed update entered permanent weights or routing keys.
- The first correct update took 57–61 ticks. The first block of 32 updates becomes permanent only when the next 32 finish. First confirmation took 120–124 ticks on the 50 visits that reached it. The ten 64- or 96-tick visits to adjustable worlds left no permanent learning.

## Verification and limits

All 183 tests passed. A second run from a clean source tree reproduced the training files, forecasts and visit scores byte for byte. The audit checked every rate and access decision, all 130 saved states and both sets of scores. It independently reconstructed the 4,911 optimizer updates through tick 6,000, decoded 183 distinct forecast files and checked samples with CPU inference. No open test history occurred in the training stream. The closed exam stayed sealed.

This is one seed and one order of familiar worlds. The three-point cutoff is a practical screen. Repeated measurements on the same questions are correlated. The comparison estimates the history effect under the lower-rate schedule and the schedule effect with five available histories. It leaves the one-history, higher-rate combination untested.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00363 and vm-00364, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The Makefile trains Matched and verifies the archived controls. Its optimizer replay is an independent check that never updates the trained model.

A clean export of `exp/vm-00365` matched the source manifest and passed 183 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep One and test whether 96-tick visits can leave useful learning. First audit a shorter confirmation delay on the recorded switches, counting mixed writes and key additions before training. Then compare accuracy after rollback on the next return. A 64-tick visit leaves very few clean updates even with a shorter delay.
