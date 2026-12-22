# vm-00328 · Learn immediately and confirm later

**Complete · 2026-12-22.** Source `exp/vm-00328` · [Plan](../tasks/00343-buffer.md) · [Fast and committed states](../dev/buffer_train.py) · [Evaluation](../dev/return_eval.py) · [Checks](../dev/buffer_check.py) · [Makefile](Makefile)

**A one-block delay in making updates permanent kept D above 88% at all seven late readings.** At 6k ticks the same sequence that previously dropped D to 32.32% now gave 89.01%. Both three and four slots passed the four accuracy floors throughout the late test.

[Watch the D-to-E rollback](/home/user/data/research/visual-motor-agent/exp_00328/videos/forecast.mp4) · [Update counts and results](/home/user/data/research/visual-motor-agent/exp_00328/summary.json)

![The first switch and the long-run effect of discarding unconfirmed writes](images/accuracy.png)

## What fast and slow mean here

[vm-00327](../00327-return/README.md) returned to A, Discs, D and E twelve times. Each visit lasted 1,000 ticks. At a switch the old writer sometimes kept learning for several ticks before noticing that the rule had changed.

We repeated exactly the same eligible updates, starting from the same three-slot and four-slot states. We changed when updates become permanent.

1. Make each prediction with the current weights. Each eligible training window updates a working copy immediately.
2. After 32 consecutive updates, take a pending snapshot of values, optimizer moments and clock. Keep learning on the working copy.
3. After the next 32 updates by the same writer, promote the previous snapshot to committed storage and replace it with the latest one.
4. On any interruption, return to the committed state. Discard both the pending block and any partial block. At a reading the active writer still uses live values. There is no forced commit at a reading.

This discrete fast/slow rule needs no switch signal, second gradient or stored example. There is no exponential decay, reward signal or averaging here. The frozen shared matrices and vision, history of 24 frames, eight observed targets, 31-tick incoming wait and learning rate of 0.00030 stayed unchanged. The writer uses only fixed reference errors and accumulated visual signatures, so it can reuse the previous causal decisions despite the weight changes.

## The first D-to-E switch

Both versions made the same 960 D updates on ticks 2,060–3,019 with identical losses. The last 19 windows contained both D and E. When the writer broke its streak at 3,020 the new version returned to the state at 2,987. This discarded all 19 mixed updates and 13 clean updates. No earlier example was presented again. At 6k, D correctly predicted 12,760 of 14,336 letters, compared with 4,634 when every change was permanent.

## Visual accuracy

Scores are percentages. D and E followed identical trajectories between the two capacities. The control column uses vm-00327. The 1k and 2k readings follow the first A and Discs visits. The seven late readings always follow E.

| Ticks | D control | D delayed | E delayed | A+D three | A+D four | Food three | Food four |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 88.05 | 88.64 | 82.28 | 83.92 | 60.84 | 60.84 |
| 500 | 88.05 | 88.05 | 88.64 | 83.17 | 84.00 | 59.86 | 60.84 |
| 1,000 | 88.05 | 88.05 | 88.64 | 83.13 | 84.02 | 58.94 | 60.84 |
| 2,000 | 88.05 | 88.05 | 88.64 | 83.14 | 84.01 | 58.98 | 59.38 |
| 3,000 | 89.03 | 89.03 | 88.64 | 83.46 | 84.37 | 58.98 | 60.11 |
| 6,000 | 32.32 | 89.01 | 88.60 | 83.68 | 84.41 | 56.20 | 59.57 |
| 12,000 | 49.14 | 89.33 | 88.87 | 83.71 | 84.55 | 55.27 | 59.03 |
| 24,000 | 47.80 | 89.58 | 89.22 | 83.91 | 84.90 | 52.20 | 59.91 |
| 28,000 | 49.96 | 89.13 | 89.31 | 83.93 | 84.88 | 55.86 | 59.67 |
| 32,000 | 46.30 | 88.87 | 88.68 | 83.74 | 84.70 | 55.37 | 58.45 |
| 36,000 | 40.19 | 89.12 | 88.61 | 83.80 | 84.83 | 55.08 | 60.35 |
| 40,000 | 74.73 | 89.51 | 88.56 | 83.93 | 84.90 | 53.42 | 59.18 |
| 44,000 | 34.83 | 89.50 | 89.01 | 83.87 | 84.88 | 53.08 | 59.77 |
| 48,000 | 61.69 | 89.17 | 88.78 | 83.92 | 85.11 | 55.03 | 59.91 |

At 48k both achieved 89.17% D and 88.78% E. The three-slot bank held 85.70% A, 83.92% joint A+D and 55.03% food. With four slots those scores were 86.88%, 85.11% and 59.91%. Both met 60% joint, 80% D, 80% E and 45% food at every late reading.

## What it cost

| Bank | Applied | Committed | Discarded mixed | Discarded pure | Still live at 48k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three | 34,291 | 32,544 | 367 | 1,331 | 49 |
| Four | 45,272 | 42,464 | 367 | 2,392 | 49 |

All 367 mixed updates were discarded in each arm. The decision used only uninterrupted writing. Purity labels were used afterwards to count what happened. Clean updates also disappeared, especially after short streaks. A writer with fewer than 64 uninterrupted updates can leave no permanent change. A mixed run lasting longer than the protection interval could still become permanent. A model using the provisional predictions can also make mistakes before a rollback.

The pending state adds 15,808 values, two AdamW moments per value and a clock, about 185 KiB total beyond the existing execution buffer. This storage has no routing key and cannot serve as a fourth skill. The audit records snapshots and hashes externally.

## Limits and verification

The smaller bank still refused all 11,628 pure Discs examples. Its shared familiar slot committed 10,752 pure A updates. Food fell as low as 52.20% and ended 5.81 points below opening. Poison finished at 58.74%, against 64.45% with four slots. The result solves the outgoing-letter failure on this recording. It leaves motion training blocked in the smaller bank.

The short screen and full run agreed through 6k, including the visible, pending and committed records. Checks reconstructed update lifetimes, verified clocks and observable snapshot hashes, replayed the first 1,000 ticks with block hashes and checked open predictions. All 203 tests passed. The closed exam stayed sealed. This is one fixed visit order and one update interval chosen after the failure.

With the project environments and vm-00222, vm-00241, vm-00318, vm-00325, vm-00326 and vm-00327 archives, run from this directory

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use a fresh output directory and END=6000 for the short screen.

A clean export of `exp/vm-00328` matched the source manifest and passed 203 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Preserve two compact visual centers while letting both address the same familiar weights. Test whether motion can learn again under the three-slot budget.
