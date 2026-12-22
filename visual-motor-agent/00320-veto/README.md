# vm-00320 · What if a full router can decline?

**Complete · 2026-12-22.** Source `exp/vm-00320` · [Plan](../tasks/00335-veto.md) · [Router](../dev/veto_route.py) · [Training](../dev/veto_train.py) · [Scoring](../dev/veto_eval.py) · [Checks](../dev/veto_check.py) · [Makefile](Makefile)

**Refusal preserved D at 88.05% and prevented the model from learning Breakout.** The same 48,000 frames previously brought D down to 6.70%. With the new rule, only the first mixed example reached the learner. It still made predictions, but paddle accuracy stayed at 1.86% against 75.29% for the original writer.

[Watch the decisions and forecasts](/home/user/data/research/visual-motor-agent/exp_00320/videos/forecast.mp4) · [Scores and diagnostic](/home/user/data/research/visual-motor-agent/exp_00320/summary.json)

![Three slots with and without refusal on Breakout](images/accuracy.png)

## One change at capacity

We resumed all three occupied slots from [vm-00317](../00317-absence/README.md) Steady at 240k, with the same private values, optimizer state, visual centers, counts and 31 preceding frames and choices. We reused [vm-00319](../00319-breakout/README.md)’s exact seed-334 recording, frozen encoder outputs and vm-00241 reference errors. Learning ran once per eligible tick on 24 past frames and eight observed targets at rate 0.00030, with frozen vision and frozen shared Transformer matrices. No boundaries, replay or labels entered training.

The writer first selects slots whose majority familiarity agrees with the frozen predictor’s error classification. Previously, a full bank had to select a writer. Now the writer declines if there is no compatible slot or their best cosine similarity is below 0.5. This is the existing threshold for opening a slot, applied at capacity. After this check, the previous eligible writer keeps priority within 0.05 of the best match.

Refusal changes neither the slot nor its accumulated visual signature and breaks the 32-proposal streak required to train. Predictions independently use the closest stored visual center given 24 frames.

## What the gate let through

The first window contained 31 Discs frames and one Breakout frame. Its similarity to the continuing Discs writer was 0.902. It received one update and a center update. Tick 2 was unfamiliar to the frozen reference. The best compatible similarity fell to 0.188. All 47,999 remaining windows were refused, including every window consisting entirely of Breakout. D’s private values, AdamW state and center stayed identical. All 896 D histories found it at every reading.

We checked whether the gate would also reject familiar material. Against the fixed opening centers it admitted every single-world window from A (17,616) and D (17,579) and 7,497 of 7,504 from Discs (99.91%). These were read-only probes from the [previous training stream](../00309-entry/README.md). The diagnostic measures admission alone on previously seen examples. It cannot establish correct assignment, transfer to new recordings or actual relearning.

## Retention and acquisition

With refusal the open A, joint A+D and forced and visual D scores stayed at 86.96%, 84.75%, 88.05% and 88.05%. Food went from 60.84% to 60.94% and poison from 66.06% to 66.02% after the single update. Both motion scores matched the control. Each letter test used 14,336 positions at +7, joint used 13,349 positions with different answers, and each Discs measure used 2,048 targets at +8.

| Ticks | D control % | D refusal % | Paddle control % | Paddle refusal % | Refused so far |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 88.05 | 1.86 | 1.86 | 0 |
| 500 | 61.93 | 88.05 | 1.86 | 1.86 | 499 |
| 3,000 | 28.86 | 88.05 | 1.86 | 1.86 | 2,999 |
| 6,000 | 20.51 | 88.05 | 1.86 | 1.86 | 5,999 |
| 12,000 | 11.35 | 88.05 | 77.25 | 1.86 | 11,999 |
| 24,000 | 6.70 | 88.05 | 75.78 | 1.86 | 23,999 |
| 28,000 | 6.70 | 88.05 | 76.46 | 1.86 | 27,999 |
| 32,000 | 6.70 | 88.05 | 76.95 | 1.86 | 31,999 |
| 36,000 | 6.70 | 88.05 | 79.98 | 1.86 | 35,999 |
| 40,000 | 6.70 | 88.05 | 79.79 | 1.86 | 39,999 |
| 44,000 | 6.70 | 88.05 | 73.24 | 1.86 | 43,999 |
| 48,000 | 6.70 | 88.05 | 75.29 | 1.86 | 47,999 |

The visual reader used Discs for every Breakout history. At 48k it hit 19 of 1,024 paddles and zero of 1,005 eligible balls within two pixels at +8. The detector found no paddle in 988 cases and no ball in 1,001. Copying the last frame hit 273 paddles and six balls. At each of the seven readings from 24k through 48k, retention passed the 60% joint, 80% D and 45% food floors and both D loss limits of two points. Ball accuracy never gained the required two points over both opening and copying. This is a negative result for continual acquisition.

## Verification and limits

All 112 tests passed. An independent implementation checked routing, refusals, optimizer state, the first 1,000 training ticks, sampled CPU predictions and all open scores. The evaluator stored one forecast set per distinct vector. All four sets matched their counterparts in vm-00319 byte for byte. The closed exam stayed sealed. This is one stream with strong visual separation, chosen after observing a failure. It leaves visually similar rules and the first mixed update unresolved.

Run from this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00309, vm-00317 and vm-00319 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00320` matched the source manifest and passed 112 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Allow one spare private vector to receive sustained requests after 32 matching proposals. Test whether it learns the paddle and protects D. Keep ball accuracy as a separate requirement.
