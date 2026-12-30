# F345 · Direction practice changes some choices

**Negative against the 60% target** · [Plan](../tasks/00333-subword-twoside.md) · [Setup](../tasks/00333-subword-twoside.json)
· [Training](../dev/subword_twoside.py) · [Loss](../dev/twoside_loss.py)
· [Decision](../dev/twoside_probe.py) · [Tests](../dev/test_subword_twoside.py)
· [CPU check](../dev/recount345.py)

On [F344](../00344-subword-direction/README.md)'s test with the two
actual neighbors, **Ordered reached 56.14%** [55.46, 56.85]. Both
requests were right only 13.76% of the time. Training on reliable
order improved accuracy relative to the identical loss with randomized
direction, but missed both absolute targets.

## Ask the same question in reverse

Four adjacent fragments A B C D each contain 16 subwords. Present
only B, ask for the preceding fragment, then ask for the following
one. The candidates are A and C. Do the same for C against B and D.
Keep [F332](../00332-subword-align/README.md) Mixed's copying,
contrastive pairing and moving-teacher prediction, and add a loss
for each real choice. Coin reverses both answer mappings half the
time for just this additional loss. The two earlier controls have
no such loss. All cells in the tables are percentages.

| Model | Independent requests | Both right | Changed choice | Previous | Next | Near vs far | Different passage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sibling | 54.99 | 11.39 | 12.80 | 64.32 | 45.66 | 71.88 | 75.89 |
| Mixed | 50.70 | 2.93 | 4.45 | 59.50 | 41.91 | 72.00 | 84.79 |
| Coin | 50.35 | 1.41 | 2.11 | 55.75 | 44.96 | 72.40 | 87.72 |
| Ordered | 56.14 | 13.76 | 15.24 | 60.39 | 51.89 | 74.81 | 88.43 |

Ordered minus Coin was +5.79 points [5.12, 6.47]. Minus Mixed was
+5.43 [4.68, 6.20] and minus Sibling +1.15 [0.32, 2.01].
Ordered scored 58.35% on the original requests and 53.93% on the
reversed ones. The position-independent target similarity baseline
got 52.34% in the original direction. There were no tied decisions.
The test excludes blank-line story transitions and resamples groups
of eight for 5,000 paired draws across 1,348 eligible passages.

## What else changed

| Model | Eight candidates | Exact new 64 | Exact old 64 | F313 | F328 | Pooled precision |
|---|---:|---:|---:|---:|---:|---:|
| Sibling | 39.49 | 94.14 | 0 | 12.63 | 11.33 | 10.99 |
| Mixed | 52.23 | 90.92 | 0 | 18.36 | 21.61 | 17.67 |
| Coin | 57.47 | 90.48 | 0 | 20.18 | 22.14 | 18.79 |
| Ordered | 59.47 | 90.19 | 0 | 20.05 | 21.09 | 18.52 |

All four preservation checks passed. Eight-way recognition improved
even in Coin. Its gain can reflect discrimination between stories
without understanding their order. Reading a new record once is a
different task from opening an old message with updated parameters.
Every old whole-root score is zero. These are open, reused diagnostic
panels, one initialization and one training stream per arm.

## Reproduce

Use source 93ef35af with recount 6c0a930c and the current Makefile.
Give DATA the parent of the archived F257, F314, F332, F344 and
transitive input directories. In this folder choose a fresh OUT.
Run `make test preflight` and check the setup against the linked
requirements before admission. Then `make run verify` runs both
arms, reloads saved weights, compares arrays and checks results on
CPU. The two 8,192-update fits took 411 and 439 seconds on the 3090
under concurrent load. Neither triggered the early stop.

The first auxiliary [audit](../dev/audit345.py) shadowed the
eight-way vote function with a binary helper after GPU verification.
The corrected recount uses distinct names. A repeat with the existing
verification file was refused by the write guard. We retained that
file separately, repeated verification from both models, compared
identical JSON and passed the CPU recount. Both dev suites passed.
No fit, setup, rule or result changed. Logs and arrays are in
`~/data/research/llm-fundamentals/exp_00345/`.
