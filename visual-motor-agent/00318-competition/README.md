# vm-00318 · Can a fourth rule share three occupied slots?

**Complete · 2026-12-22.** Source `exp/vm-00318` · [Plan](../tasks/00333-competition.md) · [Recording](../dev/competition_inputs.py) · [Routing](../dev/competition_route.py) · [Training](../dev/competition_train.py) · [Evaluation](../dev/competition_eval.py) · [Verification](../dev/competition_check.py) · [Makefile](Makefile)

**E replaced D in the same slot.** After 500 ticks of E, the model still picked D’s original slot on all 896 D histories. D accuracy had already fallen from 88.05% to 6.45%. After 48,000 ticks, the model scored 89.35% on E and 1.97% on D. Given D histories it now supplied the E answer for 10,364 of 14,336 letters.

[Watch the writer and paired forecasts](/home/user/data/research/visual-motor-agent/exp_00318/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00318/summary.json)

![D and E accuracy over time, update counts and two histories with identical endings](images/accuracy.png)

## A deliberately conflicting fourth world

This pilot used another substitution rule. The separate Breakout test starts from the same [vm-00317](../00317-absence/README.md) Steady checkpoint. Neither continuation sees the other’s data or updates.

A shifts the letters one cell, D replaces each letter with another and Discs shows moving objects. E uses the same glyphs and timing as D with a different successor for every letter. We took the first fully conflicting 16-cycle from seed 333. For example, E always moves from d to l. For each of 128 open boards at seven ages, D and E histories end on the same pixels. Only the earlier frames tell them apart. We count a paired success when the model gives both correct answers at the corresponding position seven ticks ahead.

The model continued on 96 consecutive 500-tick sequences with fresh starting boards and ages. Each transformation takes seven ticks. We carried the last 31 frames and writer choices from vm-00317, all three sets of 15,808 private values, their optimizer states and the router’s counts and sums. The 2,683,392 shared Transformer weights and [vision](../00222-duration/README.md) stayed frozen. Learning used one latest complete 24-input, eight-target window per eligible tick at rate 0.00030. There were no labels, learner resets or replay.

## Where the pause failed

Every completed window exceeded the frozen predictor’s unfamiliarity threshold. The smallest observed error was 0.10914 against a threshold of 0.03411. Only slot two, which learned D, had a majority of unfamiliar observations. The [writer](../dev/familiarity_run.py) therefore proposed it on all 48,000 ticks. Learning waited for 32 consecutive matching choices and then updated slot two 47,969 times. The pause covered the initial transition from Discs. It never restarted at a new board, so 2,945 updates crossed the 95 independent board boundaries.

The [earlier exposure](../00317-absence/README.md) protected D because the longest uninterrupted proposal streak for its slot lasted only 30 ticks. Here every private value of slot two changed and both other slots remained unchanged. At 500 ticks, even forcing slot two gave only 925 correct D letters, down from 12,623. It already supplied 6,237 E answers on D histories. The first 469 updates all came from one starting board, which cycled through the entire alphabet.

## What the model retained

Each score is a percentage. Visual lookup uses the nearest accumulated center from 24 input frames. Fixed columns always use slot two. A+D counts 13,349 conflicting positions. D+E counts all 14,336. Food measures +8 hits within two pixels on 2,048 targets.

| Ticks | A | A+D | D | Fixed D | E | Fixed E | D+E | Food |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.96 | 84.75 | 88.05 | 88.05 | 6.30 | 1.13 | 5.71 | 60.84 |
| 500 | 86.61 | 4.73 | 6.45 | 6.45 | 6.30 | 45.72 | 0.36 | 60.84 |
| 3,000 | 86.22 | 1.51 | 4.14 | 4.14 | 48.78 | 84.95 | 0.21 | 60.84 |
| 6,000 | 85.81 | 1.11 | 3.36 | 3.36 | 88.32 | 88.32 | 1.19 | 60.84 |
| 12,000 | 85.39 | 0.78 | 2.65 | 2.65 | 88.67 | 88.67 | 0.75 | 60.84 |
| 24,000 | 85.74 | 0.82 | 2.64 | 2.64 | 89.71 | 89.71 | 1.12 | 60.84 |
| 28,000 | 85.78 | 0.61 | 2.31 | 2.31 | 89.02 | 89.02 | 0.73 | 60.84 |
| 32,000 | 85.79 | 0.86 | 2.66 | 2.66 | 89.56 | 89.56 | 1.07 | 60.84 |
| 36,000 | 85.90 | 0.67 | 2.56 | 2.56 | 88.99 | 88.99 | 0.85 | 60.84 |
| 40,000 | 86.00 | 0.71 | 2.59 | 2.52 | 89.00 | 89.00 | 0.88 | 60.84 |
| 44,000 | 86.00 | 0.39 | 2.47 | 2.43 | 88.73 | 88.73 | 1.07 | 60.84 |
| 48,000 | 86.09 | 0.16 | 1.97 | 2.55 | 89.35 | 89.35 | 1.26 | 60.84 |

At 500 ticks, visual lookup still sent every E history to slot one. Choosing by error on already visible frames found slot two for all 896 and scored 45.72% on E. At 3k visual lookup picked slot two on 408 E histories and by 6k on all 896. On D it kept selecting slot two every time through 36k. This fell to 647 of 896 by 48k. Forcing the original slot at that point gave 2.55% D and 11,454 E answers on D histories. Choosing by observed error recovered only 3.17% D.

All seven readings from 24k through 48k failed the simultaneous learning test. E cleared 80% and food cleared 45%. D missed 80%, both joint tests missed 60% and both visual and fixed D fell more than two points. A stayed above 85% with small changes in retrieval. This one order and seed show what happens when the writer assigns different rules to one slot. They cannot establish how many rules the Transformer could hold with different training or routing.

## Verification and reproduction

All 155 tests passed. A separate source tree reproduced the entire input stream, frozen probe errors, routing, training losses and saved model states byte for byte. The closed exam stayed sealed. Opening forecasts and scores for the three older worlds matched the parent byte for byte. The checker reconstructs the sequence, routes, update clocks, idle states and decoded counts. It independently replays the first 1,000 ticks and checks sampled predictions on CPU. In the saved test files, Key is visual lookup, Second always uses slot two and Auto uses observed prediction error.

Use the project environments and the vm-00222, vm-00241, vm-00290, vm-00300 and vm-00317 archives. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00318` matched the source manifest and passed 155 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the existing watched Breakout court from the same starting state. Measure whether the fourth world receives enough updates to learn, which slot receives them and whether the original three skills survive.
