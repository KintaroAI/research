# F339 · Scaling a selective search tree

**Complete · Passed the 98,304-record screen** · [Plan](../tasks/00327-subword-indexscale.md)
· [Runner](../dev/subword_indexscale.py) · [Tree](../dev/scale_index.py)
· [Score](../dev/scale_probe.py) · [Tests](../dev/test_subword_indexscale.py)
· [CPU recount](../dev/audit339.py)

At 98,304 records, following 16 branches at a time recovered **72.34%**
of a full scan's ten nearest passages with **430 vector comparisons**.
Keeping records in arrival order yielded 10.68% at the same cost.
The grouped index is expensive to build and store.

## Count the comparisons

Use the 768 queries from [F331](../00331-subword-neighborhood/README.md).
Search consecutive 16-subword blocks of the open report split. Keep
repeated passages, story boundaries, punctuation and literal matches.
Use 48-byte addresses from the same frozen encoder and dictionary.
Group addresses by balanced binary partitioning and store normalized sums
in FP16 for each non-root node. At each level expand both children of
the surviving nodes and retain up to 16. Score all three individual
addresses in each final group. Repeat with the original order.

| Passages | All comparisons | Source order | Grouped | Grouped 95% interval |
|---:|---:|---:|---:|---:|
| 384 | 174 | 77.51% | 85.81% | 85.04–86.55% |
| 1,536 | 238 | 57.85% | 76.02% | 74.74–77.29% |
| 6,144 | 302 | 38.32% | 72.02% | 70.66–73.39% |
| 24,576 | 366 | 19.01% | 71.88% | 70.26–73.40% |
| 98,304 | 430 | 10.68% | 72.34% | 70.56–74.13% |

The last row costs 382 parent comparisons and 48 leaf comparisons, or
0.437% of a flat scan. Sampling 430 entries uniformly gives 0.437%
expected recall. Grouping beat source order by 61.67 percentage points
(95% paired interval 59.90–63.46). These intervals resample 48 query
galleries on one fixed bank. A tie at the tenth position divides credit.
The largest bank had 97,287 distinct addresses.

## Choose the budget

| Width | Comparisons at 98,304 | Grouped recall |
|---:|---:|---:|
| 1 | 33 | 9.17% |
| 4 | 122 | 37.97% |
| 8 | 230 | 57.20% |
| 16 | 430 | 72.34% |
| 32 | 798 | 82.73% |
| 64 | 1,470 | 89.74% |

Fixed width gives logarithmic comparison counts per query on a static
balanced index. These five sizes give no guarantee of constant recall.
At width 16, 49.19% of the results contained the actual query word and
2.73% contained another test word in its category without that word.
The latter figure misses unmarked related text. This experiment measures
agreement with the compact address space. It cannot establish that the
selected passages help a reader predict the next token.

## Cost and verification

The largest tree used **72,218,624 bytes** for the 4,718,592 bytes of
addresses, 393,216 bytes of placement and 67,106,816 bytes of summaries.
This excludes the shared codebook, weights, original text, temporary
decoded arrays and workspace. For orientation on one machine, grouping
took 16.02 s versus 0.43 s to build in source order. The width-16
measurement took 0.395 s across 768 queries and the full reference took
3.57 s. These use different routines, already expanded addresses and
different scoring work. They are not an end-to-end speed comparison.
Try compressed parents and test appends without editing old messages.

Use source `a7a265bc` on a 3090 with local data from F257, F263, F284,
F286, F310, F328, F331 and F336. In this directory run `make test preflight`,
`make run`, then `make verify` with an empty `OUT` directory for a fresh run.
The setup reproduced the prior query bytes and F336 paths before scoring.
Replay matched the complete report. An independent CPU recount checked
visited paths, exact cutoffs, returned IDs, cost and decisions. Data and
logs are under `~/data/research/llm-fundamentals/exp_00339/`.
