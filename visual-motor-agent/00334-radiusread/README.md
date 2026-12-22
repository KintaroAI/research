# vm-00334 · Let the familiar predictor handle uncertain reads

**Complete · 2026-12-22.** Source `exp/vm-00334` · [Plan](../tasks/00349-radiusread.md) · [Fallback](../dev/radiusread_eval.py) · [Checks](../dev/radiusread_check.py) · [Makefile](Makefile)

**The same weights answered more questions correctly.** Mean paired A+D rose by 3.44 points on Fixed, 3.58 on Shuffled and 7.36 on Jitter. The fallback made one prediction per history and matched the late paired scores of comparing all three predictors on their observed errors.

[Watch the first changed A forecast](/home/user/data/research/visual-motor-agent/exp_00334/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00334/summary.json)

![Nearest and fallback reads of the same trained checkpoints](images/accuracy.png)

## One decision at prediction time

The [empty-start run](../00332-fresh/README.md) sometimes routed old rule A to a new specialist. The writer already declines poor matches. We used its high-error cutoff to decide when the reader should pass a history to the familiar predictor.

Take the nearest visual key. If it represents a high-error class, require a cosine of at least 0.50. After 32 examples also require the norm of the key sum divided by its count, minus 0.05. If it fails and there is a shared familiar slot, use that slot. Otherwise keep the original choice. When there are no keys use the untouched first slot.

The rule needs the existing sums, counts and mapping. It adds no trained parameters, new model pass or retained examples. We recomputed selection and scored existing forecasts. No model was trained here. Auto provides a reference that compares all three predictors on the final eight already visible frames using the first 16 as context. Neither reader sees the future targets.

## Identical checkpoints, different choices

Loaded and Empty are development comparisons. The other three schedules use [vm-00333](../00333-interleave/README.md) and different training material. All use the same open test histories. The transferred rule had to gain two points on paired accuracy in each of these three schedules with a loss of at most one on D, E, food or poison. All three met the criterion. Loaded would miss the gain threshold.

Means in percent use seven readings from 24k to 48k, spaced 4k apart. Gains are percentage points computed before rounding.

| Stream | Nearest A+D | Fallback A+D | Gain | Auto A+D | Lowest fallback A+D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loaded | 83.90 | 85.43 | 1.53 | 85.43 | 84.36 |
| Empty | 77.65 | 85.64 | 7.99 | 85.64 | 84.22 |
| Fixed | 82.20 | 85.64 | 3.44 | 85.64 | 84.84 |
| Shuffled | 81.93 | 85.51 | 3.58 | 85.51 | 84.76 |
| Jitter | 78.16 | 85.52 | 7.36 | 85.52 | 84.37 |

Among individual skills, only A changed at late readings when switching from nearest to fallback. Every transfer schedule stayed above 60% paired A+D, 80% D, 80% E and 45% food throughout. At 48k Jitter reached 86.20% paired, up from 82.94%.

| Ticks | Fixed near | Fixed fallback | Shuffled near | Shuffled fallback | Jitter near | Jitter fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| 500 | 0.13 | 0.13 | 0.12 | 0.12 | 0.12 | 0.12 |
| 1,000 | 0.09 | 0.09 | 0.18 | 0.18 | 0.18 | 0.18 |
| 2,000 | 0.16 | 0.16 | 2.01 | 2.01 | 0.16 | 0.16 |
| 3,000 | 27.07 | 56.23 | 1.94 | 53.30 | 0.13 | 0.15 |
| 6,000 | 34.70 | 53.22 | 22.12 | 53.32 | 0.13 | 0.13 |
| 12,000 | 61.02 | 80.80 | 60.50 | 80.56 | 54.82 | 76.40 |
| 16,000 | 66.72 | 82.67 | 66.12 | 82.22 | 59.91 | 82.52 |
| 24,000 | 77.38 | 84.84 | 76.93 | 84.76 | 66.16 | 84.37 |
| 28,000 | 81.01 | 85.41 | 80.25 | 85.06 | 76.06 | 85.23 |
| 32,000 | 80.46 | 85.06 | 80.44 | 85.05 | 78.58 | 85.42 |
| 36,000 | 82.70 | 85.74 | 82.60 | 85.65 | 79.05 | 85.55 |
| 40,000 | 84.13 | 85.98 | 84.05 | 85.92 | 82.04 | 85.98 |
| 44,000 | 84.49 | 85.83 | 84.25 | 85.80 | 82.27 | 85.86 |
| 48,000 | 85.24 | 86.57 | 85.02 | 86.35 | 82.94 | 86.20 |

## What the aggregate hides

At 3k in Empty the new decision switched 621 A histories. It improved the number of correct letters on 618 histories, hurt one and tied on two. Across their 16 cells each, it corrected 8,188 answers and lost 35. It also rerouted all E histories before the first E visit. At 3k this helped 428 E histories and hurt 181. After E arrived it acquired its own key.

These A counts span all readings. The same test history can appear more than once. Helpful and harmful compare the number of correct letters per changed history. A tie can include both recovered and lost cells.

| Stream | Changed | Helpful | Harmful | Tied | Cells corrected | Cells lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loaded | 245 | 162 | 0 | 83 | 2103 | 8 |
| Empty | 1763 | 1754 | 1 | 8 | 22892 | 104 |
| Fixed | 1441 | 1417 | 6 | 18 | 18926 | 85 |
| Shuffled | 2097 | 2062 | 10 | 25 | 27408 | 120 |
| Jitter | 2082 | 1361 | 34 | 687 | 18152 | 145 |

Jitter illustrates a limit. At 6k it had seen D for only 96 ticks and had retained none of those updates. Fallback A was already 88.30%, but D was 6.80% and paired A+D just 0.13%. Changing which predictor answered could not provide the missing learning.

## Limits and verification

The hypothesis came from errors on Empty. Transfer here tests another training stream and order, with the same familiar pair and shared open questions. The assumption that a weak specialist match should revert to a familiar skill may fail on a visually diverse new world. The closed exam stayed sealed.

Independent checks reconstructed the routing decisions, verified the original and changed scores from archived forecasts and counted both gains and losses. All 132 tests passed.

From this directory with the project environments and archives vm-00290, vm-00318, vm-00332 and vm-00333, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

This is a CPU readout experiment. It reads the prior recordings and saved predictions.

A clean export of `exp/vm-00334` matched the source manifest and passed 132 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the inexpensive fallback for the next capacity test. Measure whether earlier snapshots can preserve learning during brief visits.
