# F183 · Early signals gave little benefit when heads shared a budget

**Negative · 29 December 2026** · Source `exp/00183` · Code `8a76636d`, serialization `23cb521c` · [Plan](../tasks/00171-attention-allocate.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00183/001_allocate/verified.json)

**A learned allocation reduced relative output error by 0.70% and
2.34% against sharing equally.** We required at least 5% on both
starts. On the second start a fixed split chosen on a separate
passage worked better. Even perfect foreknowledge could only gain
3.96% on the first start within these choices.

## What was adaptive

Each group contains four simultaneous heads at one position in one
layer. Use [F182](../00182-attention-budget/README.md) Search after
8, 16 and 32 leaves on each head. A group spends 64 leaves. There
are thirteen choices, uniform 16 or permutations of 32/16/8/8.
Only eight leaves per head need to be opened before deciding.
The total budget stays fixed. Whether some **questions** need much
more work than others is still open. See the [design note](../../ATTENTION_BUDGETS.md).

For each frozen start, fit an independent ridge regression per head
on the 128 validation positions predicting the change in squared
error from 8 to 16 or 32 leaves. Six standardized signals are visible
after eight reads. These are total and largest remaining summary
mass, movement since four reads, output norm, summary value spread
around the output and the remaining score range. Use penalty 16
and an unpenalized intercept. Maximize total predicted saving on
each report query using the four heads' current signals.

Fixed optimizes the same allocation on average for each layer on
validation. Random uses a seeded uniform draw among the 13 choices.
Mass gives 32 and 16 to the heads with most weight left in summaries.
Oracle sees the actual target. It measures the best possible split
within the allowed set. Only one previously inspected passage per
split, 512 groups per report start. NumPy only, no closed exam.

| Policy | Relative output error % | Mean row TV % | Remote keys per group | Allocation switches / 508 |
|---|---:|---:|---:|---:|
| Uniform | 21.16 / 22.55 | 21.88 / 21.76 | 2221 / 2221 | 0 / 0 |
| Fixed | 21.63 / 21.84 | 22.25 / 21.90 | 2222 / 2221 | 0 / 0 |
| Random | 21.80 / 22.81 | 22.17 / 22.06 | 2222 / 2221 | 464 / 469 |
| Mass | 21.02 / 22.56 | 22.27 / 22.47 | 2224 / 2221 | 28 / 40 |
| Ridge | 21.01 / 22.02 | 22.28 / 21.96 | 2223 / 2220 | 187 / 165 |
| Oracle | 20.32 / 21.07 | 22.06 / 21.65 | 2224 / 2223 | 244 / 236 |

Slashes separate starts 1461 and 1462. The output metric is the
root ratio of summed squared errors to summed squared target norms.
Ridge improved on Fixed by 2.83% and lost 0.82% respectively. Both
needed gains of at least 2%. Its TV was worse than Uniform on both.
The offline cost counts 2048 exact keys and every summary probe,
assuming cached scores. Ridge met the 2% overhead bound on this
measure. It also needs intermediate outputs at four and eight,
six statistics per head, 48 regression coefficients for the four
heads plus intercepts and 13 assignment scores. These costs and
latency are outside that key count. No evidence of a speedup.

## Verification and next test

[Implementation](../dev/attention_allocate.py) · [Tests](../dev/test_attention_allocate.py) · [Makefile](Makefile).
Run `make test preflight` against F182, review admission, then
`make run verify`. Censoring hidden diagnostics and other queries
left every learned decision unchanged. Independent enumeration
matched all 1,024 choices. Four tests and the topic suite passed.
The first JSON round-trip check failed on a tuple versus a list.
We normalized the container, repeated admission and verification,
and compared both records. Parameters, assignments and metrics
were identical. Independent rescoring checked every choice from
the F182 arrays.

Keep equal sharing as a default on this sample. Test whether the
tree can retrieve a specific distant fact that determines an answer.
Revisit allocation if that task shows substantial room to improve.
