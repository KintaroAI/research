# F00086 · How much did the average itself forget?

**Complete · Slower average held until detection · 2026-12-27** · [Plan](../tasks/00073-average-drift.md) · [Code](../dev/average_drift.py) · [Makefile](Makefile)

**The slower average started ahead and changed less while waiting.**
By the alarm, its worst increase on an earlier test was 0.01517
bits per character. The faster average's worst increase was 0.12231.
When we continued the same training to 128 new excerpts without a
split, three of the slower average's four tests crossed 0.03.

[Change the reference and step through the drift](/home/user/data/research/llm-fundamentals/exp_00086/comparison.html) · [All measurements](/home/user/data/research/llm-fundamentals/exp_00086/summary.json)

## Measure each learner against itself

[F00072](../00072-ordered-split/README.md) and
[F00078](../00078-slower-average/README.md) compared deployed pairs
to the live model just before the switch. An exponential average
can score better than Live even before the switch. We need its own
score at that point to establish how much it forgot.

Rebuild seed 2701 with Shakespeare then GPT-4 TinyStories (SG) and
the reverse (GS). Start with one randomly initialized 562,176-parameter
Transformer. As it learns the first 6,144 excerpts at 0.001, track
two weight averages with half-lives of 32 and 128 updates. Each
excerpt contains 128 targets. Neither average influences Live. No
training replay, input labels or change indicator. All four test
passages are open and never train the models.

## When the input detector actually fired

There were 83 new excerpts in SG and 75 in GS before detection.
The table measures the change in each model's own error. Positive
means damage. The last column is the faster average's drift minus
the slower average's drift.

| Order | Old test | Live | 32 | 128 | Drift avoided |
| --- | --- | ---: | ---: | ---: | ---: |
| SG | Original S | +0.29118 | +0.11229 | +0.01130 | 0.10098 |
| SG | Later S | +0.28653 | +0.12231 | +0.01517 | 0.10714 |
| GS | Original G | +0.19923 | +0.07939 | −0.00062 | 0.08001 |
| GS | Later G | +0.24196 | +0.10374 | +0.00711 | 0.09663 |

On original S the slower average began 0.02738 ahead. It lost 0.10098
less, for a lead of 0.12837 at the alarm. Across all four tests the
initial advantage ranged from 0.02738 to 0.03368. Avoided drift ranged
from 0.08001 to 0.10714. Each exceeded the required 0.03 difference.

## What the slower updates cost

Improvements on the **new** text against each model's own starting
score at the same alarm are positive in this table.

| Order | New test | Live | 32 | 128 |
| --- | --- | ---: | ---: | ---: |
| SG | Original G | 0.33282 | 0.28041 | 0.13634 |
| SG | Later G | 0.37744 | 0.30682 | 0.14855 |
| GS | Original S | 0.23274 | 0.23394 | 0.10451 |
| GS | Later S | 0.23562 | 0.24644 | 0.10989 |

Slower movement helps the earlier skill and delays adaptation on
all four new tests. Keeping the live learner alongside the average
gives the system a faster path for acquiring the new skill.

## Could we have waited longer?

We sampled at 0, 16, 32, 64, the alarm and 128. The first measured
cost above 0.03 on every old test occurred at 16 for Live and 64
for the 32-update average. None of the slower average's readings
exceeded that limit through the actual alarm.

| Hypothetical delay of 128 | Old test | 32 cost | 128 cost |
| --- | --- | ---: | ---: |
| SG | Original S | 0.18839 | 0.03671 |
| SG | Later S | 0.19352 | 0.04040 |
| GS | Original G | 0.16868 | 0.01956 |
| GS | Later G | 0.20547 | 0.03438 |

Waiting to 128 with the original training rate missed the stability
target. This is a counterfactual extension. The deployed pairs
branched earlier and changed their learning rates at the split.
Discrete observations cannot bound every intermediate score.

## Checks and limits

Run `make test run verify page` with F00072 and F00078 available.
All 13 tests passed. Live loss traces through the alarm, optimizer
state, clock, weights and both averaged models matched the two
earlier runs exactly. Checked all archived split scores and the
identity relating initial lead and drift. A full repeat matched
scores, traces and weights. The viewer passed 96 selections.

The two averages share a single training trajectory per order.
This is a measurement of where one difference arose on known
passages. It provides no universal half-life or biological time scale.
