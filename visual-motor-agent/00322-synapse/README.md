# vm-00322 · Which half should stay fixed?

**Complete · 2026-12-22.** Source `exp/vm-00322` · [Plan](../tasks/00337-synapse.md) · [Training](../dev/synapse_train.py) · [Scores](../dev/synapse_eval.py) · [Verification](../dev/synapse_check.py) · [Makefile](Makefile)

**Protecting the highest-ranked half reduced the drop at 500 ticks but left D at 4.23% after 6k ticks.** Protecting a random half left it at 4.45%. Both versions learned E. The comparison stopped at the planned 6k decision.

[Watch the forecasts and masks](/home/user/data/research/visual-motor-agent/exp_00322/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00322/summary.json)

![Forgetting under two fixed learning masks](images/accuracy.png)

## Controlled collision

D and E present the same letter boards with different transition rules. Their correct answers seven ticks ahead disagree on every position. We used [vm-00318](../00318-competition/README.md)'s exact seed-333 recording and writer choices from the [vm-00317](../00317-absence/README.md) Steady handoff. The writer proposed slot 2 throughout, waited 31 ticks, then updated it 5,969 times. Each update used the most recent 24 context frames and eight targets. The shared Transformer matrices and vision stayed frozen. There was no replay, new slot, supplied boundary or world label.

For each of the 53 private vectors we froze half the coordinates, totaling 7,904 of 15,808. Ranked scored the opening absolute change from the vm-00241 base times the square root of the inherited Adam second moment, keeping the highest scores fixed. This is a heuristic for movement and gradient scale. Shuffled used a uniform half per vector with seed 335. The masks shared 3,974 frozen coordinates. Fixed values and both optimizer moments stayed identical while the slot clock advanced. The rest trained at 0.00030. Every coordinate contributed to prediction.

## What changed

Visual accuracy in percent. Each rule has 14,336 positions. The unrestricted column is the original recording with every private coordinate plastic.

| Ticks | Unrestricted D | Ranked D | Shuffled D | Unrestricted E | Ranked E | Shuffled E |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 88.05 | 88.05 | 6.30 | 6.30 | 6.30 |
| 500 | 6.45 | 20.18 | 17.46 | 6.30 | 6.30 | 6.30 |
| 3,000 | 4.14 | 4.65 | 5.06 | 48.78 | 47.63 | 46.36 |
| 6,000 | 3.36 | 4.23 | 4.45 | 88.32 | 83.41 | 84.33 |

At 3k the reader chose the trained slot for only 408 of 896 E histories. Forcing slot 2 gave 76.66% E with Ranked and 72.95% with Shuffled. By 6k every D and E history selected that slot. The Ranked model gave E's answer on 10,975 of the 14,336 D positions. Only 1.47% of positions were correct under both rules. The failure persists when retrieval succeeds.

At 6k Ranked reached 85.81% A, 2.18% paired A+D and 60.84% food. Shuffled reached 85.82%, 1.87% and 60.84%. Both fell short of 60% paired A+D and 80% D while meeting 80% E and 45% food. Ranked lost 0.22 points of D and 0.92 of E against Shuffled. The required five-point D advantage was absent.

## Limits and verification

One ranking, one frozen fraction, one mask seed and one recording cannot rule out other importance estimators. Neither mask keeps a separate way to address the old function. We stopped before the 48k confirmation.

All 113 tests passed. Checks independently reconstructed both masks, verified all frozen values and moments, replayed the first 1,000 ticks, sampled CPU predictions and recomputed the scores. The closed exam stayed sealed. From this directory with the project environments and vm-00222, vm-00241, vm-00317 and vm-00318 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00322` matched the source manifest and passed 113 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether a full bank can recognize E as a poor match to D before allowing those updates. Compare the fixed 0.5 cutoff with the average agreement of the keys that formed D's center.
