# vm-00333 · Does the order or length of a visit matter?

**Complete · 2026-12-22.** Source `exp/vm-00333` · [Plan](../tasks/00348-interleave.md) · [Recordings](../dev/interleave_inputs.py) · [Routing](../dev/interleave_route.py) · [Learning](../dev/interleave_train.py) · [Evaluation](../dev/interleave_eval.py) · [Checks](../dev/interleave_check.py) · [Makefile](Makefile)

**The router learned with all three schedules.** Shuffling visits changed mean paired accuracy by only 0.27 points. Varying their length cost another 3.78 points. All twelve 96-tick visits ended without a single permanent update.

[Watch the first round including the 96-tick visit](/home/user/data/research/visual-motor-agent/exp_00333/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00333/summary.json)

![Order, duration, retained learning and paired accuracy](images/accuracy.png)

## Three recordings from one seed

Start like [vm-00332 Empty](../00332-fresh/README.md). Three private vectors initially copy the same vm-00241 checkpoint at 960k. The router starts with four unused visual keys, receives no world names or switches, and can refuse to update. Low-error keys share one slot. Each high-error key requires its own free slot. A new key or a new writer takes 32 consecutive proposals. We keep AdamW at 0.00030, one current example per eligible tick, no replay, and [32-update delayed confirmation](../00328-buffer/README.md). A provisional change can affect an active prediction even if it is later discarded.

Seed 348 supplies new training boards and a continuous Discs simulation. Each recording has 12 rounds of 4,000 frames. Every world appears once per round and receives 12,000 ticks in total.

- Fixed uses A, Discs, D, E for 1,000 frames each.
- Shuffled preserves the exact within-world sequences and the length of each visit. Every ordered change of world occurs three or four times.
- Jitter keeps the shuffled order. Each world receives three visits of each duration. Every letter visit starts on the same board with the same phase as in Shuffled, but the number of letter cycles varies. The Discs simulation is cut into different lengths. The first round is E for 2,000, D for 96, Discs for 504 and A for 1,400 ticks.

We read the same open test histories and fixed detector in every arm. The first 31 training frames are never padded into an update. No world label enters a decision. All three passed the 16k screen, when each had already observed 4k frames per world.

## Open results

All percentages below use nearest visual lookup unless marked Auto. Paired accuracy requires both predictions to be right where A and D differ. Auto compares three predictors on the last eight already observed frames. It is a diagnostic for whether visual lookup found the right weights.

| Ticks | Fixed A+D | Shuffled A+D | Jitter A+D | Jitter Auto A+D | Jitter D | Jitter E | Jitter food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 0.20 | 6.80 | 6.47 | 55.91 |
| 500 | 0.13 | 0.12 | 0.12 | 1.62 | 3.24 | 22.06 | 27.15 |
| 1,000 | 0.09 | 0.18 | 0.18 | 2.35 | 4.32 | 42.56 | 19.19 |
| 2,000 | 0.16 | 2.01 | 0.16 | 1.96 | 3.61 | 70.39 | 10.99 |
| 3,000 | 27.07 | 1.94 | 0.13 | 1.84 | 6.80 | 70.61 | 57.42 |
| 6,000 | 34.70 | 22.12 | 0.13 | 1.82 | 6.80 | 70.61 | 57.67 |
| 12,000 | 61.02 | 60.50 | 54.82 | 76.40 | 76.56 | 81.03 | 56.64 |
| 16,000 | 66.72 | 66.12 | 59.91 | 82.52 | 83.09 | 82.95 | 57.91 |
| 24,000 | 77.38 | 76.93 | 66.16 | 84.37 | 85.73 | 86.43 | 56.01 |
| 28,000 | 81.01 | 80.25 | 76.06 | 85.23 | 87.21 | 86.43 | 57.28 |
| 32,000 | 80.46 | 80.44 | 78.58 | 85.42 | 87.69 | 87.45 | 56.79 |
| 36,000 | 82.70 | 82.60 | 79.05 | 85.55 | 88.39 | 88.11 | 56.54 |
| 40,000 | 84.13 | 84.05 | 82.04 | 85.98 | 88.88 | 88.04 | 57.42 |
| 44,000 | 84.49 | 84.25 | 82.27 | 85.86 | 88.95 | 88.26 | 55.47 |
| 48,000 | 85.24 | 85.02 | 82.94 | 86.20 | 89.14 | 88.48 | 59.47 |

Means from seven readings every 4k from 24k to 48k follow. Every arm cleared the floors at every late reading. Across all three, the lowest scores were 66.16% paired A+D, 85.73% D, 85.16% E and 55.47% food, above 60%, 80%, 80% and 45%.

| Schedule | A | D | E | A+D | Auto A+D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 85.27 | 88.00 | 87.17 | 82.20 | 85.64 | 58.13 | 63.62 |
| Shuffled | 84.86 | 87.84 | 86.83 | 81.93 | 85.51 | 58.38 | 63.93 |
| Jitter | 81.12 | 88.00 | 87.60 | 78.16 | 85.52 | 57.00 | 63.31 |

At 16k Jitter scored 59.91% paired with the nearest key and 82.52% with Auto. The readers disagreed on 243 A histories. Of 3,888 letters there, the visual reader got 336 right and Auto got 3,537. The mean paired difference between Shuffled and Jitter nearly disappeared with Auto. That points to retrieval as a major cause of the gap. This comparison uses identical frozen checkpoints within each arm.

## What was retained

| Schedule | Updates applied | Mixed updates applied | Permanent updates | Mixed permanent |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 43,837 | 269 | 40,096 | 0 |
| Shuffled | 43,805 | 272 | 40,032 | 0 |
| Jitter | 44,047 | 268 | 40,192 | 0 |

| Schedule and visit length | Visits | No permanent update | Permanent pure updates |
| --- | ---: | ---: | ---: |
| Fixed 1,000 | 48 | 1 | 40,096 |
| Shuffled 1,000 | 48 | 1 | 40,032 |
| Jitter 96 | 12 | 12 | 0 |
| Jitter 504 | 12 | 1 | 4,224 |
| Jitter 1,400 | 12 | 0 | 15,168 |
| Jitter 2,000 | 12 | 0 | 20,800 |

Even a long visit can fail. In the fifth round the same A board interrupted learning repeatedly. In Fixed there were 17 refusals on 969 pure windows. The model applied 404 updates on pure A windows but lost every one on rollback. The 504-tick Jitter visit to that board also retained nothing. A large total number of updates hides these gaps in coverage.

## Verification and limits

The schedule and duration contrasts use just one new training seed and one shuffled order. Durations changed the content as well as the time available to learn. These visits are much longer than one observation window. No statement about arbitrary switch rates follows from passing the late floors.

The 48k jobs matched the 16k prefixes. Checks regenerated the recordings and routing decisions, verified clocks, commitments, active and pending snapshots, replayed each first 1k, checked saved forecasts and recounted the open scores. All 247 tests passed. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318 and vm-00327, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=16000 and a fresh directory for the screen.

A clean export of `exp/vm-00333` matched the source manifest and passed 247 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the specialist cutoff during readout. Separately move the pending snapshot earlier to keep a small part of a 96-frame visit without making transition mistakes permanent.
