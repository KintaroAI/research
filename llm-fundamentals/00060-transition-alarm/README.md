# F00060 · Can neighboring letters tell us when to branch?

**Complete · 2026-12-27** · [Plan](../tasks/00047-transition-alarm.md) · [Code](../dev/transition_alarm.py) · [Makefile](Makefile)

**The two temporary tables detected both original switches, then missed
12 of 32 shifted switches.** All misses came when changing from TinyStories
to Shakespeare. No tested schedule produced an early alarm. We stopped
before the ordered-text and related-story stress tests.

[Move the change by one excerpt](/home/user/data/research/llm-fundamentals/exp_00060/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00060/summary.json)

Try **shifted-GS-0** and then **shifted-GS-1**. The second case cuts one
excerpt from the end of the first text. The order of the new text stays
identical. Peak savings rose from 55.14 to 68.39 bits, crossing the
64-bit limit and changing the decision.

## A small local predictor

One slow table counts how often each character follows each of 27 possible
predecessors. It starts with half an observation in every cell. After 128
excerpts it starts a temporary copy every 16 excerpts. A second series of
copies runs eight excerpts out of phase. A new copy has exactly the slow
conditional probabilities, with the total mass of all counts reduced to
512. All predictors score every observed character given its actual
predecessor. After the 128-target excerpt, each adds its transition counts.

A copy can raise the alarm when its cumulative predictive savings over
the slow table exceed 64 bits before it expires. This choice of threshold
has no statistical guarantee. Three 27 × 27 float64 arrays use 17,496
bytes. Two accumulated scores add 16 bytes. This excludes the clock,
temporary workspace and the measurement logs. There is no training buffer,
Transformer, access to source labels or reset at a real change.

## Test the detector on the same training streams

S is normalized Shakespeare and G is GPT-4 TinyStories. In
[F00055](../00055-cold-start/README.md) a single threshold on adjusted
Transformer errors missed both switches. Here the local detector saw the
same shuffled texts. Only the first alarm counted. It had to occur within
32 excerpts of the first change and never before. The next test used
different permutations and cut 0 to 15 excerpts from the end of the first
6,144. The new text always began with its first shuffled excerpt.

| Order | On time | Delay if detected | Largest pre-change savings | Peak savings after change |
| --- | ---: | ---: | ---: | ---: |
| SG original | 1/1 | 18 | 30.02 | 107.83 |
| GS original | 1/1 | 16 | 24.23 | 68.49 |
| SG shifted | 16/16 | 26–30 | 11.26 | 87.49–133.38 |
| GS shifted | 4/16 | 17 or 19 | 33.96 | 28.58–70.20 |

In GS only cuts of 1, 3, 9 and 11 worked. The pattern repeats after eight
excerpts, the distance between temporary starts. From cut 0 to cut 15
the incoming text is identical within each order. This sensitivity suggests
testing a copy at every possible starting time. The shifted cases share
most inputs, so they measure timing sensitivity on one new shuffle.

No change in learning policy follows from this test alone. Even a reliable
alarm might split a predictor before it has learned anything worth keeping.

## Checks

Use `make test run verify page` with the open F00033 corpora. The 11 tests
passed. A second run reproduced all traces. The [independent recount](../dev/check_transition_alarm.py)
used transposed indices and cumulative counts through the previous excerpt.
It checked all scores, all first alarms, every crossing and probability
normalization across 34 schedules. The largest difference was under
0.00000000005 bits. The offline viewer passed 136 combinations of schedule,
zoom and slider endpoint in addition to checks at three widths.
