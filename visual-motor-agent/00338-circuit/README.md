# vm-00338 · Five worlds, every direction of change

**Complete · 2026-12-22.** Source `exp/vm-00338` · [Plan](../tasks/00353-circuit.md) · [Stream](../dev/circuit_inputs.py) · [Routing](../dev/circuit_route.py) · [Training](../dev/circuit_train.py) · [Evaluation](../dev/circuit_eval.py) · [Checks](../dev/circuit_check.py) · [Makefile](Makefile)

**The live predictor cleared all five accuracy floors throughout the late test. The committed copy missed one.** At 40k ticks the paddle scored 74.02% live and 68.65% committed. All 415 updates from mixed transitions were discarded. The ball still failed.

[Watch the five worlds and their writers](/home/user/data/research/visual-motor-agent/exp_00338/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00338/summary.json)

![Five-world transitions, active and committed predictions](images/accuracy.png)

## What had to survive

We continued [vm-00337 Cede](../00337-relative/README.md), preserving its final Breakout history, writer streak, accumulated keys, live weights, pending copy and committed optimizer states. Three adjustable private vectors represent Breakout, D and E. Two familiar worlds, A and Discs, read the same fixed base. They cannot adjust their weights in this bank.

Seed 353 gave 60 visits of 800 frames each. A randomized Euler circuit covered each of the 20 possible directed changes exactly three times, counting the opening change from Breakout. Each world received 9,600 frames. New letter boards and phases were generated per visit. Each motion world had one fresh continuous simulation.

The writer retained the same high-error cutoff with the relative exception. It waited for 32 identical proposals on arrival, then made one AdamW step per eligible tick at 0.00030. We kept one pending snapshot and required 32 further updates for confirmation. There was no replay, input label or supplied boundary signal.

## Open scores

At each reading we used the same keys twice. The live reading uses the currently active writer, including its unconfirmed changes. The committed reading uses the latest promoted private values. Older skills use their respective destinations in both. Percentages use the historical test denominators in this table. The two ball columns give hits out of 1,005 at +8.

| Ticks | Live A+D | Live D | Live E | Food | Live paddle | Committed paddle | Live ball | Committed ball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.19 | 89.42 | 89.29 | 55.91 | 73.44 | 77.25 | 0 | 0 |
| 500 | 86.19 | 89.42 | 89.29 | 55.91 | 75.59 | 75.59 | 0 | 0 |
| 3,000 | 86.19 | 89.27 | 89.29 | 55.91 | 68.07 | 68.07 | 0 | 0 |
| 6,000 | 86.19 | 89.27 | 88.97 | 55.91 | 68.07 | 68.07 | 0 | 0 |
| 12,000 | 86.28 | 89.40 | 88.78 | 55.91 | 73.05 | 73.05 | 0 | 0 |
| 24,000 | 86.19 | 89.44 | 89.33 | 55.91 | 72.56 | 72.56 | 0 | 0 |
| 28,000 | 86.24 | 89.55 | 89.10 | 55.91 | 72.56 | 72.56 | 0 | 0 |
| 32,000 | 86.40 | 89.56 | 88.65 | 55.91 | 72.56 | 72.56 | 0 | 0 |
| 36,000 | 86.34 | 89.49 | 88.90 | 55.91 | 73.44 | 73.44 | 1 | 1 |
| 40,000 | 86.31 | 89.63 | 88.90 | 55.91 | 74.02 | 68.65 | 2 | 3 |
| 44,000 | 86.34 | 89.36 | 88.71 | 55.91 | 75.10 | 75.10 | 1 | 1 |
| 48,000 | 86.34 | 89.54 | 89.33 | 55.91 | 74.51 | 76.37 | 2 | 2 |

The live model met 60% paired A+D, 80% D, 80% E, 45% food and 70% paddle at all seven readings from 24k to 48k. It missed the paddle floor at 3k and 6k. At 40k the committed version hit 703 paddles and the live version hit 758. A purely committed deployment would have failed the late criterion. The committed predictor recovered to 782 paddles at the final reading. At 48k both setups gave 88.09% A and 61.62% poison.

## One duplicate open question

The recording contained exactly one of the open Breakout histories and all eight of its future frames. It was zero-based row 274 at training ticks 22,533–22,564. We kept the original recording and removed the same question at every reading in a separate recount, including copying and the initial baseline. The verifier found no other exact history match across the five open sets. The closed exam stayed sealed.

| Ticks | Live paddle of 1,023 (%) | Committed paddle of 1,023 (%) | Live ball of 1,004 | Committed ball of 1,004 |
| --- | ---: | ---: | ---: | ---: |
| 24,000 | 72.53 | 72.53 | 0 | 0 |
| 28,000 | 72.53 | 72.53 | 0 | 0 |
| 32,000 | 72.53 | 72.53 | 0 | 0 |
| 36,000 | 73.41 | 73.41 | 1 | 1 |
| 40,000 | 74.00 | 68.62 | 2 | 3 |
| 44,000 | 75.07 | 75.07 | 1 | 1 |
| 48,000 | 74.49 | 76.34 | 2 | 2 |

Removing the duplicate left all decisions unchanged. Neither model gained the required two points on ball accuracy over copying and its pre-Breakout opening. The live paddle score after removal was 74.49% at 48k.

## What actually changed

Each pure window contains 32 frames from one visit. The mixed category covers the first 31 ticks of each incoming visit. These categories were applied after training.

| Source | Windows | Refused | Applied | Permanent | Discarded | Still live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 9228 | 1562 | 0 | 0 | 0 | 0 |
| Discs | 9228 | 38 | 0 | 0 | 0 | 0 |
| D | 9228 | 0 | 8895 | 8448 | 447 | 0 |
| E | 9228 | 0 | 8905 | 8448 | 457 | 0 |
| Breakout | 9228 | 0 | 8903 | 8448 | 417 | 38 |
| Mixed | 1860 | 1184 | 415 | 0 | 415 | 0 |

Of 46,140 pure windows the router accepted 44,540, with no incorrect pure assignment or wrong permanent update. This includes correct matches sent to the frozen base. Each trainable specialist committed 8,448 new updates. At the opening transition, 32 of the 54 old provisional Breakout updates were promoted and the other 22 discarded. The 415 mixed updates themselves never became permanent. Key sums can still change on accepted mixed inputs.

Mixed updates applied by source → destination are below. Each off-diagonal cell covers three switches. Every entry is provisional and none survived. The results summary includes per-visit delays. The full [routing trace](/home/user/data/research/visual-motor-agent/exp_00338/Cede/selection.npz) contains the decisions.

| Departing world | A | Discs | D | E | Breakout |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | — | 0 | 0 | 0 | 0 |
| Discs | 0 | — | 0 | 0 | 0 |
| D | 41 | 32 | — | 35 | 31 |
| E | 37 | 32 | 37 | — | 33 |
| Breakout | 36 | 33 | 34 | 34 | — |

## Verification and limits

The 48k job matched its 6k prefix. Independent checks regenerated the schedules and observations, checked all proposals, slots, confirmations and clocks, replayed the first 1,000 ticks, and rescored both sets of forecasts. All 318 tests passed. The result covers one schedule with long visits. The frozen pair demonstrates retention by using the original model. Only the other three private predictors can continue adapting.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318 and vm-00337, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 and a fresh directory for the screen.

A clean export of `exp/vm-00338` matched the source manifest and passed 318 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test a sixth world that differs from D on only three successors. Count predictions on exactly the cells where old and new rules disagree.
