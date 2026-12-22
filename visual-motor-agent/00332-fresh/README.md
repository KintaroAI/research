# vm-00332 · Can an empty router find four keys for three slots?

**Complete · 2026-12-22.** Source `exp/vm-00332` · [Plan](../tasks/00347-fresh.md) · [Recruitment](../dev/fresh_route.py) · [Learning](../dev/fresh_train.py) · [Evaluation](../dev/return_eval.py) · [Checks](../dev/fresh_check.py) · [Makefile](Makefile)

**Yes on this stream.** Starting from the same predictor in every slot, the router found a shared slot for A and Discs and recruited a separate slot for each new letter rule. It passed the four floors at all seven late readings. Retrieval was fragile early on. At 3k, visual A accuracy fell to 31.89% while the correct slot still scored 88.76%.

[Watch the keys appear and compare predictions](/home/user/data/research/visual-motor-agent/exp_00332/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00332/summary.json)

![Allocation, active writers and retrieval on an initially empty bank](images/accuracy.png)

## What started empty

We took a single pretrained Transformer from [vm-00241](../00241-discs/README.md) at 960k. It already knew A and moving Discs. Its frozen matrices were shared. Each of three private slots started with the same 15,808 private values and inherited AdamW state. Neither arm inherited a D or E specialist. Opening accuracy was 6.80% on D and 6.47% on E.

Loaded inherited four visual sums, counts and their assignments from the opening of [vm-00329](../00329-twokeys/README.md). Empty began without keys. Both had room for four 4,096-coordinate sums in single precision and three sets of private parameters. We froze vision, used one current-window update at 0.00030 when admitted, and kept the [32-update confirmation rule](../00328-buffer/README.md). There was no replay or synthetic term.

We used the same 48k ticks as vm-00327, starting at the first A frame. The first 31 frames could not supply a complete training window. The router observed 24 context frames and eight completed targets. Prediction at an open reading used only the supplied 24-frame history.

## How Empty assigned the slots

Each incoming history first competes against keys of the same frozen prediction-error class. Cosine must reach 0.50, with a tighter cutoff for mature high-error keys. If no match clears the cutoff, the router needs 32 consecutive unassigned requests in the same class to open a key. Each high-error key needs a free private slot. Low-error keys share the first low-error slot. If the required capacity is unavailable, learning and memory updates are refused. The predictor can still read the closest existing key. The base is used before any key has opened.

The allocation times below are ticks from the start of the recording. The world names come from a retrospective check. The learner saw neither names nor boundaries.

| World | Allocated | Key | Slot | Loaded confirmed | Empty confirmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 63 | 1 | 1 | 10752 | 10752 |
| Discs | 1053 | 2 | 1 | 9920 | 9952 |
| D | 2032 | 3 | 2 | 11040 | 10784 |
| E | 3043 | 4 | 3 | 10752 | 10784 |

Loaded made 42,464 updates permanent. Empty made 42,272 permanent, discarded 2,884 and still had 48 live at the end. Of the mixed windows, Loaded trained on 355 and Empty on 268. Neither retained any of these updates in committed weights. Key sums can still include mixed histories.

## Open results

The same seed-342 stream visited A, Discs, D and E for 1,000 ticks each, repeated twelve times. Scores are percentages using nearest visual lookup unless marked Auto. Paired accuracy counts the 13,349 locations where A and D disagree and both answers must be right. Food is a motion hit rate. Higher is better.

| Ticks | Loaded A+D | Empty A+D | Empty A | Empty Auto A | Empty D | Empty E | Empty food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 88.09 | 88.09 | 6.80 | 6.47 | 55.91 |
| 500 | 0.10 | 0.10 | 87.96 | 87.96 | 6.82 | 6.40 | 54.39 |
| 1,000 | 0.10 | 0.10 | 88.02 | 88.02 | 6.82 | 6.37 | 53.86 |
| 2,000 | 0.17 | 0.15 | 88.73 | 88.74 | 6.78 | 6.49 | 56.98 |
| 3,000 | 44.53 | 15.92 | 31.89 | 88.80 | 49.09 | 3.47 | 55.62 |
| 6,000 | 43.30 | 29.63 | 57.62 | 88.85 | 47.08 | 43.94 | 55.32 |
| 12,000 | 77.65 | 65.30 | 73.48 | 88.82 | 80.27 | 82.92 | 55.62 |
| 24,000 | 82.75 | 73.60 | 78.33 | 89.15 | 85.55 | 87.30 | 58.50 |
| 28,000 | 83.37 | 77.95 | 81.45 | 88.80 | 87.03 | 88.46 | 57.67 |
| 32,000 | 83.26 | 77.61 | 80.56 | 88.55 | 88.21 | 88.66 | 56.98 |
| 36,000 | 84.09 | 75.71 | 78.68 | 88.66 | 88.54 | 88.75 | 58.59 |
| 40,000 | 84.32 | 77.95 | 80.61 | 88.46 | 88.78 | 89.79 | 56.93 |
| 44,000 | 84.55 | 79.69 | 82.44 | 88.90 | 89.36 | 89.20 | 57.28 |
| 48,000 | 84.95 | 81.03 | 83.48 | 88.52 | 89.42 | 88.43 | 57.76 |

At 3k, 621 of 896 A histories were sent to the new D specialist. At 6k the shared slot received only 538 A histories. By 48k it received 843. Auto asks all three predictors to forecast the last eight already-observed frames from the first 16 and picks the smallest combined latent and image error. It costs extra prediction work and is used as a diagnostic. It changes no weights.

Mean scores from 24k through 48k follow. Every late checkpoint came after E.

| Router and reader | A | D | E | Paired A+D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loaded Key | 87.25 | 87.71 | 88.35 | 83.90 | 57.66 | 63.92 |
| Loaded Auto | 88.72 | 87.71 | 88.35 | 85.43 | 57.66 | 63.92 |
| Empty Key | 80.79 | 88.13 | 88.66 | 77.65 | 57.67 | 63.89 |
| Empty Auto | 88.72 | 88.13 | 88.66 | 85.64 | 57.67 | 63.89 |

Empty first passed all four visual floors at the 12k reading. Across the seven late readings its minima were 73.60% paired, 85.55% D, 87.30% E and 56.93% food, above 60%, 80%, 80% and 45%. The retained D and E gains show new learning. The earlier A collapse illustrates why a drop in routed accuracy alone cannot establish that weights forgot a skill.

## Verification and limits

The same frozen base both defines familiarity and provides the initial weights. The policy assumes familiar tasks can safely share a slot. We used one order and one seed, and the repeated open test histories are familiar to the research process. The closed exam stayed sealed.

The 48k run matched both 6k prefixes. Independent checks reconstructed recruitment times, assignments, mixed-window counts, optimizer clocks and promotions. The first 1,000 ticks were replayed independently. The saved forecasts were checked against the model and rescored. All 231 tests passed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00327 and vm-00329, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 and a fresh directory for the screen.

A clean export of `exp/vm-00332` matched the source manifest and passed 231 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Vary visit order and duration with new training material. Test whether the same similarity cutoff that protects a specialist during writing can prevent wrong predictions on A.
