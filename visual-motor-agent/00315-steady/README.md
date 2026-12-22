# vm-00315 · Pause learning when the writer changes

**Complete · 2026-12-22.** Source `exp/vm-00315` · [Plan](../tasks/00330-steady.md) · [Pause rule](../dev/steady_train.py) · [Training](../dev/ongoing_train.py) · [Checks](../dev/steady_check.py) · [Makefile](Makefile)

**A 31-tick pause after each writer change raised D accuracy at 48k from 77.69% to 88.05%.** Random pauses with the same number of updates per slot reached 80.56%. The learner saw no switch labels and never replayed a skipped window. Learning was slower at first.

[Watch the switches and forecasts](/home/user/data/research/visual-motor-agent/exp_00315/videos/forecast.mp4) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00315/summary.json)

![Which examples were skipped and how the three policies scored](images/accuracy.png)

## What changed

One Transformer has three sets of 15,808 private parameters, each with its own AdamW moments and clock. The starting [vm-00241](../00241-discs/README.md) weights at 960k knew A (shift the board) and Discs (motion). D substitutes each letter. We froze vm-00222 vision, kept the shared weights fixed and used a learning rate of 0.00030.

We reused the 48,000-frame A-first stream from [vm-00309](../00309-entry/README.md) on the RTX 4090. The Provisional router proposes one slot to train on each 24-frame input and eight already observed targets, starting at tick 38. All policies have identical proposals and open lookup choices. Routing continues while the weights, moments and clock of a skipped writer stand still.

* **All** uses every completed example. We reused the [vm-00310](../00310-ongoing/README.md) run.
* **Steady** updates only if the most recent 32 proposals agree, including the current proposal. At startup it compares all proposals available. A change resets a 31-tick countdown, even during a pause. This rule only needs a previous slot and a counter.
* **Matched** randomly skips the same number per slot between each pair of saved states, including the 1k audit. The control knows future totals and uses seed 329.

## What the learner missed

Over 170 world changes the writer changed 200 times. The first skip came at 556 for Steady and 543 for Matched. Both updated slots 1, 2 and 3 exactly 17,206, 17,979 and 6,983 times. World labels below are for diagnosis.

| Policy | Single-world writes | Mixed writes | Total | Wrong slot on single-world writes |
| --- | ---: | ---: | ---: | ---: |
| All | 42,693 | 5,270 | 47,963 | 7 |
| Steady | 41,628 | 540 | 42,168 | 0 |
| Matched | 37,603 | 4,565 | 42,168 | 5 |

Steady dropped 4,730 mixed and 1,065 single-world examples, including all seven routing mistakes. The 540 mixed examples it kept went to the previous world's slot while the router was still catching up. We counted 276 D→A, 193 D→Discs, 70 A→D and one A→Discs. A pause can prevent contamination after a switch is detected. It cannot undo the updates already made.

## Acquisition and retention

The primary reader uses the nearest committed visual center from 24 frames. Joint requires both forecasts correct at +7 where A and D disagree (13,349 positions). D uses all 14,336 letters. Food counts 2,048 Discs targets within two pixels at +8. All scores are percentages.

| Tick | All joint | Steady joint | Matched joint | All D | Steady D | Matched D | Steady food |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 6.80 | 6.80 | 6.80 | 55.91 |
| 500 | 0.15 | 0.15 | 0.15 | 6.76 | 6.76 | 6.76 | 53.81 |
| 3,000 | 18.71 | 9.26 | 10.14 | 20.66 | 11.65 | 11.90 | 56.45 |
| 6,000 | 34.50 | 27.45 | 33.57 | 36.15 | 29.02 | 35.07 | 57.47 |
| 12,000 | 61.23 | 81.80 | 56.32 | 64.14 | 84.15 | 58.98 | 58.35 |
| 24,000 | 75.63 | 83.91 | 80.01 | 78.00 | 86.47 | 82.34 | 60.30 |
| 36,000 | 76.05 | 85.55 | 81.48 | 78.01 | 87.83 | 83.74 | 56.93 |
| 48,000 | 76.16 | 85.59 | 78.79 | 77.69 | 88.05 | 80.56 | 58.64 |

Steady first met 60% joint, 80% D and 45% food together at 12k. Matched first passed at 24k. Both held all three at 24k, 36k and 48k. All missed D at every check. At 48k Steady also scored 87.83% A and 64.75% poison.

Steady averaged 87.45% D and 85.02% joint over those three late checks. Its D gain was **9.55 points over All and 5.24 over Matched**, clearing both two-point targets. Joint gained 9.07 and 4.92 points respectively. Which updates were skipped mattered even at equal counts.

[Using the true change times](../00314-selective/README.md) gave 78.79% D at 6k against only 29.02% here. By 48k that gap was down to 1.17 points. In a post hoc breakdown at 48k, Steady got 407/2,048 D letters correct if the board had just appeared and 12,216/12,288 across the other six starting ages. The first age accounts for 1,641 of 1,713 misses. Use the [age count script](../00314-selective/README.md#checks-and-limits) with `Steady` in place of `Pure`.

## Verification and scope

The audit reconstructed the masks, checked clocks and untouched state, compared common prefixes, replayed the first 1,000 ticks and recounted the saved forecasts. The closed exam remained sealed. This is one known stream with a fixed routing trace independent of the learning weights. Removing wrong single-world writes as well as mixed examples leaves their separate effects unresolved.

Use the project environments and vm-00222, vm-00241, vm-00290, vm-00294, vm-00309 and vm-00310 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00315` matched the source manifest and passed 108 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat All and Steady on a second recording with the same pause, learning rate, checkpoint and criteria. Check whether slower acquisition and the concentration of errors on newly visible boards persist.
