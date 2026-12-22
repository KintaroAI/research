# vm-00349 · Unequal visits favor gentler restarts

**Complete · 2026-12-22.** Source `exp/vm-00349` · [Plan](../tasks/00364-uneven.md) · [Stream](../dev/uneven_inputs.py) · [Routing](../dev/uneven_route.py) · [Rates](../dev/uneven_train.py) · [Audit](../dev/uneven_check.py) · [Makefile](Makefile)

**The smaller restart rate helped on a second schedule.** Quarter raised the lowest late live paddle score from 67.29% to 77.15% and the mean from 74.80% to 79.44%. Every late check passed for both live and committed predictions. But all eight trainable visits of 64 or 96 ticks retained no weight updates.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00349/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00349/summary.json)

![Unequal visit durations and paired restart results](images/accuracy.png)

## Matched comparison

We restarted the [vm-00340](../00340-repack/README.md) endpoint, just as in [vm-00341](../00341-resident/README.md) and [vm-00345](../00345-temper/README.md). All six skills had prior training. The circuit used seed 364 and every directed change twice. Each world still appeared for 8,000 ticks across ten visits. The lengths below were shuffled independently per world. No boundary or world labels were available for learning.

Standard used 0.0003 for every update. Quarter used 0.000075 throughout a continuous run that began without an optimizer history, otherwise 0.0003. Both arms had the same visual choices, two saved AdamW histories, four independent private vectors and a fixed base predicting A and Discs. Vision and shared matrices stayed frozen. The earlier immediate updates to the D and F keys were used. No replay.

## Results

Scores below are percentages except the last column. D+F requires both answers on the 2,688 conflicting cells. The live reader includes provisional steps. The committed reader uses only the weights retained after confirmation.

| Tick | Standard paddle | Quarter paddle | Standard kept | Quarter kept | Quarter A+D | Quarter D+F | Quarter ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 75.59 | 75.59 | 75.59 | 75.59 | 86.19 | 85.42 | 0 |
| 500 | 78.03 | 77.34 | 73.14 | 76.37 | 86.19 | 85.38 | 0 |
| 3,000 | 74.12 | 74.41 | 74.12 | 74.41 | 86.19 | 85.42 | 0 |
| 6,000 | 74.12 | 74.41 | 74.12 | 74.41 | 86.19 | 85.42 | 0 |
| 12,000 | 80.37 | 79.20 | 80.76 | 79.69 | 86.19 | 85.42 | 0 |
| 24,000 | 67.29 | 77.15 | 67.29 | 77.15 | 86.33 | 85.57 | 1 |
| 28,000 | 67.29 | 77.15 | 67.29 | 77.15 | 86.28 | 85.83 | 1 |
| 32,000 | 67.29 | 77.15 | 67.29 | 77.15 | 86.20 | 85.79 | 1 |
| 36,000 | 80.66 | 82.13 | 80.66 | 82.13 | 86.20 | 85.79 | 1 |
| 40,000 | 78.61 | 79.20 | 74.22 | 75.20 | 86.20 | 85.75 | 0 |
| 44,000 | 81.25 | 81.64 | 81.25 | 81.64 | 86.21 | 85.75 | 1 |
| 48,000 | 81.25 | 81.64 | 81.25 | 81.64 | 86.22 | 85.83 | 1 |

The smaller rate raised the worst live reading by 9.86 points and the average by 4.63. These are differences before rounding. Standard missed the paddle floor at 24k, 28k and 32k for both readers. Repeated readings of the same stored predictor are not independent failures. Quarter's lowest late committed score was 75.20%. Live D and E stayed at least 89.01% and 89.06%, food was 55.91% and poison 61.62%. Both policies scored at most one ball hit in 1,005 at each late reading.

## What was actually retained?

Each arm had 21 cold starts. Sixteen reached a permanent change and replaced an older history. Five ended early without evicting anything. Quarter made 17,282 smaller steps and 12,838 ordinary ones. Both arms retained 7,072 correct new updates for each of D, E, Breakout and F. All 453 mixed-window updates rolled back. Of 30,120 current steps, 28,288 were retained, 1,794 discarded and 38 remained live. The inherited F tail separately confirmed 32 and discarded 26.

| Visit length | Trainable visits | Without retained steps | Retained steps across visits |
| --- | ---: | ---: | ---: |
| 64 | 4 | 4 | 0 |
| 96 | 4 | 4 | 0 |
| 128 | 4 | 0 | 128 |
| 192 | 4 | 0 | 384 |
| 320 | 4 | 0 | 896 |
| 512 | 4 | 0 | 1664 |
| 768 | 4 | 0 | 2688 |
| 1152 | 4 | 0 | 4224 |
| 1792 | 4 | 0 | 6784 |
| 2976 | 4 | 0 | 11520 |

Each writer needed 32 successive proposals. A block of 32 weight updates then needed a second block to confirm it. This protects against brief mistakes, but a short visit can leave no retained weight update. The immediate key policy still added 33 pure observations in each 64-tick D or F visit and 65 in each 96-tick D or F visit. At 128 ticks each of four visits retained 32 steps. These are observed results under one schedule, not hard duration limits.

## Verification and limits

We verified the inputs, all choices and rates, early optimization through tick 1,000 including a warm return, accepted and discarded updates, and predictions. No complete input duplicated any of the 5,632 open histories. Both fresh 6k prefixes matched their own longer run, including the committed scores. All 390 tests passed. The closed exam stayed sealed. With only one new schedule, discrete readings and a previously trained bank, we cannot claim continuous stability or acquisition from short visits.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318 and vm-00340, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

END=6000 in a separate output directory runs the short screen.

A clean export of `exp/vm-00349` matched the source manifest and passed 390 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether these return dynamics also preserve a newly recruited specialist after just 500 F ticks. Try a smaller first pending block for short visits and audit mixed updates again.
