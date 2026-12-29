# F206 · Save effort on easy queries and spend it on hard ones

**Negative for disagreement** · [Protocol](../tasks/00194-attention-credit.md)
· [Reader](../dev/attention_credit.py) · [Independent audit](../dev/audit206.py)
· Code `e4e05448` · `exp/00206` · [Scores](/home/user/data/research/llm-fundamentals/exp_00206/001_credit/verified.json)

The online schedule respected its allowance exactly. It increased
error on both the ordinary and hardest questions. Even the oracle
for this limited choice of reads lost to the steady budget overall.
The next comparison should change the menu of reads before investing
in a more complicated decision rule.

## What the reader can do

Take the F178 saved queries from four late 128-byte windows in each
8K passage. Preserve the F178 beam, four exact leaves and local keys.
Time8 covers each rejected interval with eight chronological means.
Cheap uses four. Disagree compares sibling mass differences from the
four provisional scores with a threshold calibrated on validation.
Mass uses their total mass, Reverse prefers low disagreement. The
alternative to accepting the coarse answer is a new 16-group read.
Score all chosen values with the current query. The original dense
model provides evaluation data only.

A unit is a 64-wide dot product or weighted value contribution. Add
one unit per interval to the gated policies for scalar decisions.
For each rejected interval Time8 uses 16 units. Cheap with the gate
uses 9. Upgrading after the coarse pass costs 37 in total. Save on
the first three questions, then spend once per four with the last
read using the balance. Each head and window keeps its own budget.
The total is 32 upgrades per 128 questions. No borrowing. A separate
Exact arm buys one dense answer from savings when affordable. Include
the coarse work, route probes and every opened record. Full attention
at every step would exceed the routine budget. A nonnegative balance
keeps cumulative query work within O(n log n) for this fixed-width
hierarchy. This measures modeled work on an existing index.

## Results

Each start contributes 8,192 report queries from one shared passage.
The hard subset comprises the 13 largest cheap squared errors in each
128-query window, determined after prediction. Lower relative RMS
is better. Entries show starts 1461 / 1462. Fine is an unequal-cost
reference. Random and Periodic choose one upgrade per group, Oracle
uses the largest true reduction inside that same group. This oracle
does not optimize every possible schedule.

| Policy | All | Hard | Ordinary | p95 relative | Charged units | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Cheap | 0.1607 / 0.1615 | 0.2042 / 0.2101 | 0.1532 / 0.1533 | 0.6154 / 1.3783 | 7,135,232 | 1,017 |
| Time8 | 0.1508 / 0.1515 | 0.1903 / 0.1959 | 0.1440 / 0.1442 | 0.6038 / 1.3458 | 8,642,560 | 1,217 |
| Fine | 0.1388 / 0.1400 | 0.1739 / 0.1802 | 0.1329 / 0.1334 | 0.5698 / 1.2799 | 11,657,216 | 1,617 |
| Disagree | 0.1556 / 0.1565 | 0.1972 / 0.2030 | 0.1485 / 0.1488 | 0.6045 / 1.3688 | 8,642,560 | 1,742 |
| Mass | 0.1556 / 0.1567 | 0.1971 / 0.2035 | 0.1486 / 0.1489 | 0.6038 / 1.3551 | 8,642,560 | 1,742 |
| Reverse | 0.1555 / 0.1562 | 0.1978 / 0.2032 | 0.1482 / 0.1484 | 0.6040 / 1.3440 | 8,642,560 | 1,742 |
| Periodic | 0.1555 / 0.1563 | 0.1974 / 0.2027 | 0.1484 / 0.1486 | 0.6025 / 1.3553 | 8,642,560 | 1,742 |
| Random | 0.1555 / 0.1565 | 0.1973 / 0.2036 | 0.1484 / 0.1486 | 0.6041 / 1.3615 | 8,642,560 | 1,742 |
| Exact | 0.1582 / 0.1590 | 0.2013 / 0.2078 | 0.1508 / 0.1508 | 0.6072 / 1.3730 | 8,596,288 | 16,486 |
| ExactRandom | 0.1582 / 0.1590 | 0.2010 / 0.2073 | 0.1509 / 0.1509 | 0.6075 / 1.3696 | 8,596,288 | 16,486 |
| Oracle | 0.1535 / 0.1542 | 0.1879 / 0.1934 | 0.1477 / 0.1479 | 0.6049 / 1.3670 | 8,642,560 | 1,742 |
| ExactOracle | 0.1573 / 0.1580 | 0.1965 / 0.2029 | 0.1506 / 0.1506 | 0.6090 / 1.3716 | 8,596,288 | 16,486 |

Disagree upgraded 220 and 212 of 832 hard queries against Random's
193 and 190. This small targeting advantage did not reduce error.
The primary rule increased overall error by 3.24% and 3.29% against
Time8. Even the restricted Oracle paid too much on ordinary questions.
Its hard gains were below 2% on each start.

Exact used 64 full reads per start and left 46,272 units unused. Only
six and four landed in the hard subset. This fallback can recover
an exact saved answer, but spending on distant records indiscriminately
left less detail for other questions. Its peak was 13.55 times Time8.
See the archive for mean total variation, balances and conditional
costs. No generation, end-to-end performance or speed measurement.

## Checks

On the two validation and report captures all 32,768 native outputs
agreed within 0.000004. Seven tests, the shared suite, causal edits,
identical-key and hidden-spike controls, a full replay and a separate
recount of decisions and budgets passed. Use the F178 archive and
check the admission evidence before the second command. Two worker
processes were used here.

```sh
work=$(mktemp -d)
make OUT="$work" CPU=../dev/venv/bin/python WORKERS=2 test preflight
make OUT="$work" CPU=../dev/venv/bin/python WORKERS=2 run verify audit
```
