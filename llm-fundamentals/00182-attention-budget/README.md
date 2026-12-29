# F182 · One search can grow all the way to full attention

**Negative on the selection test · 29 December 2026** · Source `exp/00182` · Code `12a14e21` · [Plan](../tasks/00170-attention-budget.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00182/001_budget/verified.json)

**[Open the interactive budget explorer](/home/user/data/research/llm-fundamentals/exp_00182/001_budget/comparison.html).**
Increase the read budget on a real attention row. Opening every leaf
restored both the attention weights and the resulting vector to
numerical precision in all 8,192 sampled reads. Average error fell
at each step. The search priority still missed the chosen quality
target at modest budgets.

## Procedure

[Offline replay](../../ATTENTION_REPLAY.md) supplied the last 128
positions on each of the 16 heads across all layers, two starts
and two 8,192-byte F178 captures per start. Each pair of starts
uses the same underlying text. Report row 32 was already studied
in F179. No Transformer call, training, GPU or closed exam.

The reader keeps the latest 129–256 bytes exact. The other 7,936
bytes initially have five summaries, each a mean key and mean
value with a count. Select the remaining node with the highest
query score on its mean key. Descend by the higher-scoring child
to a 32-byte leaf. Replace that leaf with exact entries and leave
the siblings in the queue. A new request continues this search.
Every byte is represented once. At each stop we recompute the
weighted sum on this partition. Details remain in storage.

Recent picks the newest leaves. Permuted runs the same selection
as Search, then flips fixed random address bits within each initial
root. It preserves interval sizes and number of probes at every
step. It also retains the broad root choices, so its comparison
isolates the finer addresses. The selector sees only the current
query and prefix. Full attention supplies the evaluation target.

## Report results

Relative error is the square root of total squared error divided by
total squared dense output norm, expressed as a percentage. Slashes
separate starts 1461 and 1462. TV measures attention-row distance.
Remote entries include exact and summarized votes. Key probes are
cumulative selection work beyond those votes. Counts are rounded.

| Exact leaves | Search % | Recent % | Permuted % | Search TV % | Remote entries | Probes |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30.19 / 31.62 | 30.19 / 31.62 | 30.19 / 31.62 | 29.00 / 29.23 | 5 / 5 | 5 / 5 |
| 1 | 28.99 / 29.74 | 29.04 / 30.40 | 29.44 / 30.56 | 28.01 / 28.16 | 40 / 40 | 13 / 13 |
| 2 | 28.33 / 29.06 | 28.81 / 30.11 | 28.75 / 29.72 | 27.50 / 27.50 | 71 / 71 | 14 / 13 |
| 4 | 26.96 / 27.94 | 27.95 / 29.25 | 27.65 / 28.54 | 26.45 / 26.63 | 135 / 135 | 17 / 16 |
| 8 | 24.33 / 25.48 | 26.96 / 28.35 | 25.73 / 26.94 | 24.59 / 24.68 | 263 / 264 | 26 / 26 |
| 16 | 21.16 / 22.55 | 25.35 / 26.17 | 22.73 / 23.87 | 21.88 / 21.76 | 520 / 520 | 43 / 43 |
| 32 | 17.01 / 17.22 | 19.63 / 20.72 | 18.94 / 19.04 | 17.85 / 17.37 | 1034 / 1033 | 78 / 77 |
| 64 | 9.60 / 9.92 | 13.54 / 14.50 | 13.34 / 12.95 | 11.22 / 10.91 | 2060 / 2059 | 148 / 144 |
| 128 | 3.57 / 3.85 | 7.29 / 4.42 | 6.54 / 7.17 | 4.03 / 3.99 | 4107 / 4107 | 273 / 273 |
| 248 | ≈0 | ≈0 | ≈0 | ≈0 | 7936 | 491 |

Search cut error versus Recent by 16.5% and 13.9% at 16 leaves,
but only 6.9% and 5.5% versus Permuted. We required at least 10%
against both. Neither start halved the initial error by 32 leaves.
Opening the first leaf increased squared error on 7.7% and 1.9%
of report reads. Even the jump from 32 to 64 worsened 3.7% and
0.1%. The correct normalization of a vote can change every other
vote. Do not assume monotonic improvement on individual queries.

## Checks and reuse

[Selector](../dev/attention_progressive.py) · [Evaluation](../dev/attention_budget.py) · [Explorer](../dev/attention_budget_page.py) · [Tests](../dev/test_attention_budget.py).
Run `make test preflight` with F178 available, review the checks,
then `make run verify`. Five tests and the topic suite passed.
Independent raw-mean ranking reproduced four complete leaf orders.
Future edits had zero effect. Native outputs agreed within 0.0000035.
Uniform keys gave errors below 2e-16. One artificial spike hidden
in a large region produced TV above 0.999. Maximum output norm
error at full budget was below 8e-15 and TV below 3e-16.
Verification reproduced three positions per head, checked all
records and regenerated the page. Separate calculations checked
the totals and intervals' sizes. The explorer passed real browser
interaction checks at widths 320, 390, 768 and 1440.

These are reads from unchanged dense histories. More accurate
individual reads do not imply a speedup or better reasoning.
At full budget this implementation also pays for 491 probes.
Next test whether the limited early signals predict where to
spend more reads at fixed total cost.
