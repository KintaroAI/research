# vm-00293 · A predictor's own surprise can open a slot

**Complete · 2026-12-22.** Source `exp/vm-00293` · [Plan](../tasks/00308-surprise.md) · [Assignment and training](../dev/surprise_train.py) · [Readout](../dev/surprise_eval.py) · [Audit](../dev/surprise_check.py) · [Makefile](Makefile)

**One alarm on the first D episode was enough to give D its own predictor.** On returning to A, joint accuracy stayed at 86.79% by the end of that visit. Without the alarm it fell to 0.30%. Both runs finished above 86% after D returned. The important difference was what happened while D was absent.

[Watch the first encounter with D and the subsequent forecasts](/home/user/data/research/visual-motor-agent/exp_00293/videos/forecast.mp4) · [Decisions and open readings](/home/user/data/research/visual-motor-agent/exp_00293/summary.json)

![First D decision, writer counts and joint accuracy through five visits](images/accuracy.png)

## The decision

We started three full copies of vm-00241 at 960k, each with its own optimizer state. Vision stayed frozen at vm-00222. This was a fresh order and content, with no replay. The 816,000 ticks were 240k of A, 96k of D, 240k of Discs, 120k of A and 120k of D. We used new letter boards and part of a seed 2 passive Discs recording. Every 500-tick boundary was known. The controller saw only the opening 24 frames of an episode when choosing which copy would receive its 469 updates.

**Near** compares a visual key with the accumulated slot centers by cosine. It opens a spare for a best match below 0.50 and otherwise keeps the previous writer when within 0.05 of the best match. **Surprise** also checks whether that choice can predict frames 17–24 from frames 1–16. Once a slot has 32 writes, its error must exceed three times its own running average to raise an alarm. A better occupied alternative must have sufficient history and an acceptable error by its own standard. If none qualifies, take a spare when available. Only the selected slot updates its key, weights and running error.

For the first 480 episodes both policies gave A to slot 1. On the next episode that copy's error rose from a running mean of 0.01729 to 0.22017, **12.73 times** the mean. It still beat both unused copies at 0.22388 each. Surprise nevertheless assigned the example to slot 2. This was the only alarm and the only override of its own visual proposal. It changed the future keys and choices as well.

| Visit | Episodes | Near slot | Surprise slot |
| --- | ---: | ---: | ---: |
| A | 480 | 1 | 1 |
| D | 192 | 1 | 2 |
| Discs | 480 | 2 | 3 |
| A again | 240 | 1 | 1 |
| D again | 240 | 1 | 2 |

No policy changed slots within any visit. Near left its third copy unused. Both policies had access to all three copies during open evaluation.

## What the predictors retained

For the primary readout, each copy predicts the last eight observed frames of a 24-frame history from the first 16. The copy with the smallest sum of latent and pixel mean squared errors then predicts the eight future frames. Joint counts how often both rules are correct where their targets conflict, 13,349 letter positions at +7. D uses all 14,336 positions. Food counts targets within two pixels at +8.

| Tick | Event | Near joint | Surprise joint | Near D | Surprise D | Surprise food |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 240,000 | End A | 0.19 | 0.19 | 6.68 | 6.68 | 55.91 |
| 240,500 | First D | 86.46 | 86.25 | 89.33 | 88.12 | 55.86 |
| 264,000 | 24k into D | 86.39 | 86.69 | 88.53 | 88.67 | 55.81 |
| 336,000 | End D | 86.45 | 86.63 | 88.55 | 88.46 | 55.91 |
| 576,000 | End Discs | 86.45 | 86.64 | 88.55 | 88.46 | 59.67 |
| 576,500 | First A again | 13.76 | 86.75 | 20.03 | 88.46 | 59.67 |
| 696,000 | End A again | 0.30 | 86.79 | 6.28 | 88.46 | 59.67 |
| 696,500 | First D again | 86.47 | 86.67 | 88.87 | 88.10 | 59.67 |
| 816,000 | End D again | 86.45 | 86.88 | 88.44 | 88.64 | 59.67 |

The last four visit ends averaged 64.91% joint with Near and 86.73% with Surprise. The 21.82-point gain cleared the ten-point criterion. Surprise passed 60% joint, 80% D and 45% food together at all 30 required readings from 264k. Near passed 22. All eight failures occurred during the second A visit.

From the first completed D episode, the separate minima for joint, A, D, food and poison were 86.25%, 88.72%, 87.86%, 52.59% and 60.99% with Surprise. Near reached lows of 0.30%, 87.40%, 6.27%, 54.25% and 61.43%.

**A cheaper lookup also worked with Surprise.** Using the visual sums alone to select a single future forecast passed all 34 readings after the first D episode. Joint averaged 86.25% over the last four endpoints. With Near, the same lookup passed none and averaged 0.44%. For example, at 336k it sent all 896 A and all 896 D histories to the first copy. Comparing predictions on the visible suffix instead found A in an unused copy. The audit computes all predictions for both policies. A deployment using the visual readout could skip the three suffix forecasts at test time.

## Checks and limits

The checker reconstructs pixels and keys, assignments, alarms, clocks and idle states. It checks the common prefix, replays the opening episode of each visit and recounts every open prediction at 46 readings per arm. All 83 tests passed. The closed exam stayed sealed.

The threefold test encountered one very large error. This gives little evidence for the exact threshold, or for robustness to unexpected motion or changing display speeds. It still uses full copies, long visits and known episode boundaries.

Use the CPU and CUDA project environments and the vm-00222 and vm-00241 archives. The Makefile creates the motion tape.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00293` matched the source manifest and passed 83 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the same stream to test whether simply requiring a relative improvement from a competitor can protect A and D. Keep the common readout and report every reading during each absence.
