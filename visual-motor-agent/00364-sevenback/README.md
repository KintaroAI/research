# vm-00364 · Seven worlds return with one saved optimizer history

**Complete · 2026-12-22.** Source `exp/vm-00364` · [Plan](../tasks/00379-sevenback.md) · [Stream](../dev/sevenback_inputs.py) · [Routing](../dev/sevenback_route.py) · [Updates](../dev/sevenback_train.py) · [Scoring](../dev/sevenback_eval.py) · [Visits](../dev/sevenback_visits.py) · [Audit](../dev/sevenback_check.py) · [Movie](../dev/sevenback_media.py) · [Makefile](Makefile)

**One saved AdamW history was enough on this 48,000-tick stream.** The seven-world model kept all nine prediction scores above their thresholds at every one of 130 checks, both with live weights and with confirmed weights. All five adjustable specialists continued learning. The comparison that saved every available history fell below the paddle threshold, even though it recovered by the end. This is a useful reason to keep the smaller policy for now. The comparison also changed how often the learner used a reduced rate.

[Watch the returns, active writers and actual forecasts](/home/user/data/research/visual-motor-agent/exp_00364/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00364/summary.json)

![Seven-world return schedule, paddle scores and paired predictions](images/accuracy.png)

[Per-visit results](/home/user/data/research/visual-motor-agent/exp_00364/visits.json) · [Starting checkpoint](../00363-seventh/README.md)

## The comparison

Both policies resumed vm-00363 Trade at its last real tick with G still active, including 57 provisional updates, the optimizer clock and both visual guard sums. Seed 379 gave each world 12 visits of 64 to 1,994 ticks. Every ordered switch occurred twice, including the first switch from G to D. Six worlds received 6,857 ticks each and G received 6,858. Letter visits drew fresh boards and phases. Each motion simulator continued on its own clock.

The movie shows the training stream and, separately, predictions for open test cases at visit ends. The learner saw pixels from one continuous recording, without a schedule, labels or resets of its state at switches. It used a 24-frame history to predict eight future frames. Only completed observations could trigger learning, at most one update per tick. There was no training replay. Vision, the reference predictor and the shared Transformer matrices stayed fixed. A and Discs shared the reference. Each of Breakout, D, E, F and G had 15,808 adjustable values.

**One** retained the optimizer history of the last confirmed writer. **Keep** began with exactly the same single history for G, then saved one for every specialist that earned one. Each missing history meant resetting Adam's moments and clock and using a quarter learning rate for the entire uninterrupted run. A returning writer with a saved history used the full rate. Both policies used the same frozen error signal, visual keys and delayed updates, so the training assignments were identical.

| Across 48,000 ticks | One | Keep |
| --- | ---: | ---: |
| Peak saved histories | 1 | 5 |
| Peak persistent specialist bytes | 573,696 | 1,079,552 |
| Cold starts | 54 | 5 |
| Saved histories evicted | 45 | 0 |
| Updates at quarter rate | 30,116 | 3,135 |
| Total gradient updates | 31,481 | 31,481 |

One stayed under 634,624 bytes throughout. Of the quarter-rate updates, 29,498 in One and 3,079 in Keep came from windows entirely inside the intended world. The remaining 618 and 56 respectively crossed a boundary. Each additional pair of Adam moments cost 126,464 bytes. Keep exceeded the budget as soon as it stored its second history. As in vm-00363 these counts include private vectors, saved moment pairs, visual keys and two delayed key sums. They exclude the shared model, vision, fixed reference, active and pending copies, metadata, recordings and audit files.

## Retention

Scores use the visual reader. Live predictions include provisional changes. Kept predictions use only confirmed weights. Letter pairs require both answers correct on the same cell where the two rules differ, given different histories ending in the same board. Letter and motion scores use the seventh and eighth future frames respectively. Breakout uses a two-pixel tolerance.

The entries below are **minimum percentages over the 71 readings from tick 24,000 onward**, including visit boundaries. Each metric has its own minimum.

| Open measure | Floor | One live | One kept | Keep live | Keep kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| A+D | 60 | 86.20 | 86.20 | 86.10 | 86.10 |
| D+F | 60 | 85.86 | 85.79 | 85.86 | 85.83 |
| D+G | 60 | 87.31 | 87.31 | 87.09 | 87.09 |
| F+G | 60 | 87.11 | 86.90 | 86.64 | 86.63 |
| D | 80 | 89.14 | 89.14 | 88.71 | 88.71 |
| E | 80 | 88.59 | 88.71 | 88.31 | 88.07 |
| G | 80 | 89.56 | 89.53 | 89.77 | 89.71 |
| Discs food | 45 | 55.91 | 55.91 | 55.91 | 55.91 |
| Breakout paddle | 70 | 76.66 | 77.25 | 68.36 | 67.38 |

**At tick 48,000**, both policies passed every accuracy floor. Checking only this last point would have hidden the paddle failures.

| Final score | One live | One kept | Keep live | Keep kept |
| --- | ---: | ---: | ---: | ---: |
| A+D | 86.29 | 86.29 | 86.34 | 86.34 |
| D+F | 86.01 | 86.01 | 85.86 | 85.86 |
| D+G | 88.32 | 87.87 | 88.39 | 87.95 |
| F+G | 87.46 | 87.11 | 87.37 | 87.13 |
| D | 89.38 | 89.38 | 89.56 | 89.56 |
| E | 89.11 | 89.11 | 88.98 | 88.98 |
| G | 89.77 | 89.83 | 89.84 | 89.95 |
| Discs food | 55.91 | 55.91 | 55.91 | 55.91 |
| Breakout paddle | 78.32 | 78.32 | 75.59 | 75.59 |
| DFG | 87.03 | 86.81 | 87.00 | 86.77 |

D+F+G (DFG) requires all three correct on the union of the 5,376 disputed cells. Discs poison stayed at 61.62%. The final ball scores were 2/1,005 for One and 1/1,005 for Keep. Ball prediction remains effectively unsolved.

### G after eviction

One discarded G's saved optimizer history at tick 120 when D first confirmed a block. On G's first return after 3,305 ticks away, paired D+G was 87.95% before the new frames arrived. The 96-tick visit allowed 37 correct G updates, all later discarded. The next G visit lasted 384 ticks and first confirmed new work on its 124th tick. After G's longest absence of 9,083 ticks its live entry score was 87.69%. Every G return started without a saved G optimizer in One. Its lowest live D+G score across all readings was 86.94%. D also continued learning, so this paired score depends on both specialists.

### Where extra memory fell short

Keep first crossed below 70% paddle on a live reading at 18,930 (69.73%). Later, after the longest Breakout absence of 11,461 ticks, its 384-tick visit ended at tick 30,775 with 79.39% live and only 68.36% kept. Once provisional changes rolled back, the weaker confirmed predictor remained. The next 64-tick visit could not confirm a correction. The same 700/1,024 predictor accounted for all ten late live misses and twelve late kept misses. A different kept reading at 43,895 scored 690/1,024 (67.38%). These repeated measurements of the same predictor should not be counted as independent failures.

| Tick | One live paddle | One kept | Keep live paddle | Keep kept |
| --- | ---: | ---: | ---: | ---: |
| 0 | 81.64 | 81.64 | 81.64 | 81.64 |
| 5,513 | 77.34 | 78.12 | 70.80 | 70.21 |
| 18,930 | 78.91 | 79.79 | 69.73 | 73.05 |
| 24,000 | 79.79 | 79.79 | 73.05 | 73.05 |
| 30,775 | 79.88 | 78.42 | 79.39 | 68.36 |
| 30,935 | 78.42 | 78.42 | 68.36 | 68.36 |
| 33,527 | 78.42 | 78.42 | 68.36 | 68.36 |
| 33,719 | 78.22 | 78.71 | 76.95 | 73.63 |
| 43,895 | 76.66 | 77.25 | 71.68 | 67.38 |
| 48,000 | 78.32 | 78.32 | 75.59 | 75.59 |

## Speed of returning to learning

We measured each active destination before entry and at exit for all 12 visits, including the shortest. Five visits per destination were longer than 384 ticks and also had an intermediate measurement. Differences below give **One minus Keep in percentage points**. Each visit has equal weight. D and G use D+G, F uses D+F, E uses its overall score and Breakout uses paddle. The live entry scores help distinguish inherited gaps from learning during a visit.

| Visit | One entry | Keep entry | Live at 384 | Live exit | Kept at 384 | Kept exit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 87.74 | 87.71 | +0.03 | +0.06 | -0.02 | +0.03 |
| E | 89.04 | 88.97 | -0.19 | +0.05 | -0.05 | +0.08 |
| F | 86.13 | 86.01 | -0.02 | +0.06 | +0.02 | +0.12 |
| G | 87.73 | 87.62 | -0.04 | +0.08 | +0.07 | +0.11 |
| Breakout | 80.27 | 74.96 | +1.70 | +3.75 | +2.91 | +5.53 |

One had no unique threshold miss and never trailed by the planned three points on any of these means. Its largest letter deficit was 0.19 points. For Breakout, One averaged 80.12% live at exit versus 76.37% for Keep. One already led at entry, so the exit advantage does not establish faster improvement. Across the visits the mean change from entry to exit was −0.15 points for One and +1.41 for Keep. The histories and the frequency of quarter-rate learning changed together. This experiment cannot isolate those two effects.

### How much learning stuck

- All 60 visits to adjustable specialists produced a correct write within 57–61 ticks, with median 60. The first confirmation of new work took 120–124 ticks on the 50 visits that reached it. All ten 64- and 96-tick visits failed to confirm any new work. All 50 visits of 128 ticks or longer confirmed some. The other 24 visits went to the fixed reference worlds.
- Of 31,481 updates per arm, 28,640 became permanent, 2,803 were discarded and 38 remained provisional. Every adjustable specialist kept 5,728 new updates. All 699 writes spanning world changes rolled back. No mixed or wrong update entered permanent weights or routing keys. There were 4,195 outright refusals.
- At tick 7 the inherited G run confirmed 32 steps made before the experiment. The other 25 inherited steps were discarded. None of these 57 steps count toward the new updates above. The policies’ saved histories first differed at tick 120, and their cold-start status first differed at tick 3,365. The next prediction loss differed at tick 3,366. They received the same observations and training slots throughout.

## Evidence and limits

The 130 checkpoints include every visit boundary and each planned intermediate reading. These are open probes of familiar skills. No open 24-frame history appeared in the training stream. The closed exam stayed sealed. A single schedule with stable rules can reveal a failure, but cannot establish generalization, indefinite retention or the speed of adapting to a changed rule. One key can serve multiple worlds. The six visual keys made the same familiar open assignments at every reading. These probes do not show how the router would respond to another novel world.

All 167 tests passed. An independent AdamW implementation reproduced all 4,911 updates per arm through tick 6,000. A fresh rerun on the same GPU using the archived source reproduced the full 48,000-tick stream, routing, both sets of training outputs, all 336 forecast archives, 520 score files and both visit tables byte for byte. The separate audit checked the decisions, snapshots, clocks and score counts across the whole run and compared sample forecasts on CPU.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00351 and vm-00363, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The visits file records before, mid and after scores and the fate of updates. The check target independently replays optimizer steps for verification. None of those steps are used as learning examples.

A clean export of `exp/vm-00364` matched the source manifest and passed 167 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Separate optimizer retention from the rate schedule. On the same switches, keep the saved moments but apply the same quarter-rate runs as One, then compare paddle stability and recovery. Short visits still need a separate test of earlier confirmation with explicit checks for contamination.
