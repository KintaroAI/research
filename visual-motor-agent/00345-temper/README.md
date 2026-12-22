# vm-00345 · Use smaller updates when optimizer history is missing

**Complete · 2026-12-22.** Source `exp/vm-00345` · [Plan](../tasks/00360-temper.md) · [Schedule](../dev/temper_route.py) · [Learning rates](../dev/temper_train.py) · [Scoring](../dev/resident_eval.py) · [Audit](../dev/temper_check.py) · [Makefile](Makefile)

**All four specialists could keep learning and both readers passed every late check.** The worst late live paddle score rose from 68.07% to 75.88%. The average rose from 75.81% to 78.31%. The ball still scored at most two hits in 1,005.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00345/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00345/summary.json)

![Paddle forecasts and update sizes across the same six-world visits](images/accuracy.png)

## The single change

We repeated [vm-00341 Replace](../00341-resident/README.md) starting at the [vm-00340](../00340-repack/README.md) endpoint. A specialist that no longer had an AdamW history kept its own values and started with zero moments and clock. For that uninterrupted run it used 0.000075, a quarter of the ordinary learning rate. Any later activation that still had a saved history used 0.0003. The rate was fixed for the run, including after the first promotion. There was no label or switch signal in this choice. Two captured GPU update graphs implement the rates.

The 60 visits, their lengths of 800, all observations, visual assignments, private values at entry to the experiment, two optimizer histories, waiting periods and confirmation rule matched the control. The fixed reference controls the assignment independently of specialist training. We reused the assignment file and checked it separately. Each step used one newly completed window. No experience replay, key guard, or changes to shared matrices or vision.

## Forecasts

The live reader includes provisional updates. The committed reader uses only the values kept after block confirmation. The score for D+F is joint accuracy on the three conflicting letters per matched board. Paddle scores are percentages of 1,024 open cases. The ball column counts live hits out of 1,005.

| Ticks | Prior paddle | Live paddle | Committed paddle | Live A+D | Live D+F | Ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 75.59 | 75.59 | 75.59 | 86.19 | 85.42 | 0 |
| 500 | 75.59 | 75.59 | 75.59 | 86.19 | 85.38 | 0 |
| 3,000 | 75.59 | 75.59 | 75.59 | 86.16 | 85.53 | 0 |
| 6,000 | 78.52 | 78.81 | 78.81 | 86.16 | 85.53 | 0 |
| 12,000 | 77.05 | 76.76 | 76.76 | 86.16 | 85.57 | 0 |
| 24,000 | 79.10 | 79.69 | 79.69 | 86.17 | 85.60 | 1 |
| 28,000 | 79.10 | 79.69 | 79.69 | 86.29 | 85.49 | 1 |
| 32,000 | 68.07 | 75.88 | 77.15 | 86.29 | 85.49 | 2 |
| 36,000 | 73.14 | 77.15 | 77.15 | 86.32 | 85.75 | 2 |
| 40,000 | 79.98 | 78.22 | 76.76 | 86.39 | 85.68 | 2 |
| 44,000 | 79.79 | 80.08 | 80.08 | 86.30 | 85.60 | 1 |
| 48,000 | 71.48 | 77.44 | 77.44 | 86.25 | 85.68 | 1 |

At 32k, 777 live paddle locations were right, up from 697, and 790 committed locations were right, up from 749. The change was uneven. At 40k it cost 18 live paddle hits. The worst committed reading rose from 71.48% to 76.76% and the late mean from 76.27% to 78.28%. The mean live paired D+F score moved down from 85.78% to 85.61%. Live D and E stayed at least 89.41% and 88.25% respectively at late readings. Food was 55.91% and poison 61.62%.

## Update access and limits

There were 28 cold starts and 28 evictions. Of 30,129 updates, 21,079 used the smaller rate and 9,050 the ordinary rate. Each of the four specialists retained 7,040 correct updates. No mixed or wrong update entered permanent storage. The policy did not buy stability by removing access to training. Its persistent private values, moments and routing sums still total 587,776 bytes. This excludes working state, including the execution graphs.

All 379 tests passed. Both readers and the update trace matched the independent 6k screen on the repeated prefix. The verifier reconstructed the assignments and rates, checked ownership and retention, replayed training through tick 3,350 including warm reentry, and checked predictions. The closed exam stayed sealed. These readings are discrete samples on one known order. We chose the change after seeing the original dip. Neither stability between readings nor generalization to new orders follows from this result.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00340 and vm-00341, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Set END=6000 in another empty output directory for the short screen.

A clean export of `exp/vm-00345` matched the source manifest and passed 379 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test variable visit durations and a different order. Check the same update rule with the delayed key mechanism, which addresses a separate failure.
