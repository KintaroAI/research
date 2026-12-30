# F341 · What can a reader find between background merges?

**Complete · Missed the retention target** · [Plan](../tasks/00329-subword-forest.md)
· [Implementation](../dev/forest_runs.py) · [Runner](../dev/subword_forest.py)
· [Scoring](../dev/forest_probe.py) · [Tests](../dev/test_subword_forest.py)
· [CPU recount](../dev/audit341.py)

With the last eight merges pending, **Regroup recovered 58.32%** of
the exact top ten at 430 comparisons per query. This beat **13.49%**
from linking the same sealed batches, but kept only **80.62%** of the
72.34% recall from grouping the entire bank. The target was 90%.
The smallest, latest trees supplied disproportionately few results.

## One beam across nine trees

Replay the [F339](../00339-subword-indexscale/README.md) passage stream
in 256 batches of 384 records. Each record covers 16 subwords and has
a frozen 48-byte key. The original packets and the payload positions
stay fixed. Group each batch using F339's balanced partitioning, then
publish an immutable tree. When the two newest trees have the same
size, replace them with one tree covering both ranges. Repeat until
the remaining sizes are distinct.

* **Join** adds two summaries and a root with links to the earlier
  trees. Each root carries its sum in FP64, so creating a link needs
  no earlier keys.
* **Regroup** reads the original keys in those two ranges again and
  builds an entirely new grouped index while the previous trees stay
  available. Only publish the replacement when it is complete.

Pin the reader's view just after the last batch is published, with
eight merges still pending. The nine trees have 128, 64, 32, 16, 8,
4, 2, 1 and 1 batches in arrival order. Check that they still give
the same hashes after all eight replacements. Score the pinned view
first. The *complete* rows below use the final single tree.

Start at the tallest tree. Offer the children of the survivors plus
the children of any trees entering at this height. Each candidate
covers the same number of records at this stage. Score the children
against the query, keep at most B globally, then go down one level.
Break ties in visit order. Score three individual keys for every final
survivor. With D levels and R trees, the reader compares at most
2BD + 2R internal vectors and 3B keys. Under this schedule D and R
grow logarithmically. The bound assumes earlier merges kept up.

## Recovery of the full scan's ten nearest records

| Index | Comparisons at widths 8 / 16 / 32 | Recall at 8 | Recall at 16 | Recall at 32 |
|---|---:|---:|---:|---:|
| Source order | 230 / 430 / 798 | 5.42% | 10.68% | 17.71% |
| Pinned Join | 234 / 430 / 794 | 7.51% | 13.49% | 23.29% |
| Pinned Regroup | 234 / 430 / 794 | 41.60% | **58.32%** | 71.18% |
| Pinned Regroup, Q64 | 234 / 430 / 794 | 38.76% | 55.04% | 69.27% |
| Complete Join | 230 / 430 / 798 | 7.53% | 13.11% | 23.27% |
| Complete Regroup and whole-bank grouping | 230 / 430 / 798 | 57.20% | 72.34% | 82.73% |

Source order and whole-bank grouping reuse the two F339 reference
indexes. Full regrouping reproduced the whole-bank layout, summaries,
paths and scores exactly. Q64 repeats the pinned Regroup search with
physical [one-bit coordinates](../00338-subword-tinyindex/README.md)
at each scored internal node. It uses the original leaf scoring.

At width 16 the cost was 0.437% of the 98,304-record bank. The
95% interval for pinned Regroup was 56.63–60.09%. It beat Join by
44.83 points (42.96–46.78) and source order by 47.64 (45.91–49.52).
It missed the target of 65.11% by **6.79 points** (5.43–8.09). A
wider search reached 71.18% using 0.808% of the bank, still below
the 82.73% achieved by whole-bank grouping at a similar budget.

At width 16, pinned Regroup returned the literal query marker 46.93%
of the time and a different same-category marker without it 2.83%
of the time. For Join the figures were 34.70% and 4.97%. For
whole-bank grouping they were 49.19% and 2.73%. These proxies miss
related passages without a marker.

We kept all 768 F339 queries and allowed repeated passages and exact
word matches. We split ties at the tenth place within 1e−9 and
calculated recall as the shared mass in the two lists divided by ten.
The paired intervals resample the 48 galleries 5,000 times within
orientation. The bank and queries were reused. A high recall measures
agreement with the compact address space. We did not test whether the
selected passages improve next-token prediction.

### Does a later batch get a turn?

| Batches, oldest first | Support | Pinned Join | Pinned Regroup | Whole-bank grouping |
|---:|---:|---:|---:|---:|
| 128 | 3,758 | 10.51% | 65.65% | 71.34% |
| 64 | 2,101 | 16.90% | 62.83% | 75.63% |
| 32 | 921 | 19.76% | 52.44% | 73.40% |
| 16 | 442 | 6.56% | 32.13% | 67.87% |
| 8 | 211 | 15.17% | 21.33% | 69.67% |
| 4 | 145 | 9.66% | 8.28% | 64.83% |
| 2 | 47 | 21.28% | 12.77% | 74.47% |
| 1 | 37 | 24.32% | 5.41% | 67.57% |
| 1 | 18 | 55.56% | 11.11% | 50.00% |

At width 16, the six youngest trees contributed 900 units of available
mass. Regroup recovered **209** and whole-bank grouping recovered
**610** from these same records. Late entrants meet survivors already
selected for their similarity to the query. This could put them at a
disadvantage. Tree size, age and entry depth all vary together here.
A useful next test would rotate the assignment of records to the nine
sizes and reserve a temporary place for a new entrant at fixed cost.

Support is the full scan's top-ten mass out of 7,680 across the same
queries. Some of these groups are very small. Differences could reflect
passage mix as well as entry depth.

## What does the background work cost?

| Publications | Key decodes | Partitions | Projection scores | Index bytes written | Seconds |
|---|---:|---:|---:|---:|---:|
| Join through snapshot | 98,304 | 32,512 | 4,816,896 | 69,547,888 | 12.41 |
| Join final eight | 0 | 0 | 0 | 49,280 | 0.014 |
| Regroup through snapshot | 688,896 | 229,129 | 48,889,344 | 474,072,064 | 97.45 |
| Regroup final eight | 195,840 | 65,272 | 19,235,328 | 134,493,184 | 32.08 |

Each partition computes two seed projections and five assignment
projections per input key. Across all 511 publications, Regroup decodes
each key nine times, performs 68,124,672 projections and writes
608,565,248 index bytes. One whole-bank build from the same packets
would need 10,321,920 projections. These counts exclude the cost of
sorting, hashing, normalization, dictionary access and scratch space.
Build times are single-process observations, including the publication
checks. They vary with system load.

Each Join replacement adds 6,160 bytes. The largest Regroup
replacement required 67,504,128 bytes and took 16.73 seconds. Keeping
the old snapshot alive as later replacements publish, peak live index
bytes reached 69,597,168 for Join and 168,777,728 for Regroup. These
figures include positions, summaries, root sums and two 64-bit references
per link. They exclude allocator overhead, leaf packets and test staging.

At width 16, the pinned reader scores 382 internal vectors and 48 leaf
keys. FP16 uses 393,472 message bytes per query. Q64 uses 26,752.
Adding 192 bytes of positions and 49,152 bytes of dictionary references
gives 442,816 and 76,096 bytes respectively. Count all requested entries
before cache reuse. These counts exclude the common query decode.
The shared store has 4,718,592 bytes of leaf packets and a 4,194,304-byte
dictionary, in addition to any original text and model.

The vectorized test reader stages each snapshot into contiguous arrays
once. This extra linear copy costs 67,483,720 bytes for the nine FP16
trees, or 4,586,440 bytes in Q64, including their sizes and positions.
The Q64 comparison compresses the read snapshot only. The publisher
still builds the FP16 versions. Fewer comparisons alone cannot establish
a serving speedup. This simulation has one publisher, complete batches
and a pinned reader. It does not measure concurrent publication,
crash recovery or the cost of a backlog.

## Verification and reproduction

Three tests checked the publication schedule, budgets, ties, decision
boundaries and delayed entry. A deliberately damaged route missed the
late positive group. Exhaustive search recovered all 1,152 positions
once each in the unequal test forest. Qualification bound the archived
inputs, rebuilt both F339 prefix indexes and replayed the width-16
reference on 98,304 records with matched rankings. CPU replay matched
the saved results byte for byte. An independent recount checked all
1,022 publication records, stored summaries, routes, scores, segment
support, proxies, budgets and intervals. The closed exam stayed sealed.

Use NumPy 2.4.2 and the archived inputs in [the Makefile](Makefile).
The run used one CPU thread with a 12 GB process address-space cap.
Peak measured process RSS was 1.23 GiB during the primary run.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00329-subword-forest.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
