# F639 · Can a similarity graph stay within a logarithmic budget for writes too?

[Explore costs and outcomes](/home/user/data/research/llm-fundamentals/exp_00639/001_cap/index.html) · [Data, logs and snapshots](/home/user/data/research/llm-fundamentals/exp_00639/001_cap/) · [Plan](../tasks/00627-e5-cap.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed on the original stream.** At 131,072 passages the bounded graph
kept **545 of 580** exact old successes (94.0%, article interval 91.5–96.2%).
The target was 522. Building it and answering all 6,296 requests used
90.83 million similarity evaluations, 40.9% of the flat scan's 222.04
million. Every single operation stayed within its limit. We still need to
test different insertion orders.

**The loss came from how we built the graph.** On the stock graph, both
ways of limiting search kept the same 561 exact old successes as native
search. Building a cheaper graph while holding traversal fixed cost
2.76 percentage points of retention (paired 95% interval −5.26 to −0.62).
That comparison changes several link maintenance rules together.
It does not identify the single most important rule.

## What changes on a write

Keep the original vectors. A new arrival starts high in a sparse graph,
descends toward similar records and explores a frontier of 32 at the base.
At most 16 semantic links per joined level go out from the new point. Test
neighbor diversity until the budget runs out, then fill from the nearest
remaining candidates. On an existing full list, accept a reverse edge only
if it improves on the worst cached neighbor. Protect both directions of
the arrival chain at the base. The chain guarantees a path between any
two points, but search can run out of comparisons before following it.

With n visible records, b = floor(log₂ n), B = 352 + 94 max(0, b − 10),
L = floor(b/4). Clip the sampled insertion level to L. Limit traversal
to B scores across levels, with at most 64 at each upper level. A write
can spend another 64 per joined level for diversity. Maximum at 131,072
is 1,010 per read and 1,330 per write. Direct array access, bounded degree,
fixed frontier size, cached reverse distances and resetting only visited
flags keep non-scoring work bounded per expansion. There is no background
repair pass. At fixed dimension these rules allow O(log n) work per operation,
O(N log N) for N inserts and O(N) requests. Quality has no such guarantee.

The [implementation](../dev/e5_memory/cap_index.hpp) preallocates for a
known maximum of 131,072 entries and five levels. Initial allocation,
saving or restoring the index, and offline validation are separate.
A larger implementation must provision more levels or cap height.
These limits describe this algorithm. Stock HNSW does not enforce them.

## Matched retrieval

Use the frozen E5 vectors, original arrival order and exact results from
[F624](../00624-e5-growth/README.md). Run the same 638 old prompts and
128 linked prompts at every prefix. Add 168 newer prompts only at the end.
Return four distinct original IDs. A success requires **all** annotated
support to be present. The column Flat counts successes at each prefix.
All other columns count how many of **those same successes** survive.
Time and Near use the two online trees. H32 is the [F631](../00631-e5-graph/README.md)
stock graph with search width 32. Cut stops its native trace at B and
takes the best distinct items seen if clipped. Same runs the bounded
traversal on that stock graph. Bound builds and searches within budget.

| Passages | Flat | Time | Near | H32 | Cut | Same | Bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 632 | 604 | 627 | 631 | 630 | 630 | 627 |
| 2,048 | 631 | 547 | 611 | 630 | 630 | 630 | 626 |
| 4,096 | 628 | 473 | 578 | 626 | 625 | 625 | 619 |
| 8,192 | 624 | 401 | 514 | 623 | 623 | 623 | 618 |
| 16,384 | 616 | 354 | 417 | 613 | 613 | 613 | 609 |
| 32,768 | 606 | 305 | 343 | 596 | 596 | 596 | 584 |
| 65,536 | 596 | 296 | 269 | 580 | 580 | 580 | 572 |
| 131,072 | 580 | 267 | 199 | 561 | 561 | 561 | 545 |

At the end Bound lost 35 old hits against Flat and gained two, for
547/638 overall. Its four results shared 2,309 of 2,552 IDs with Flat,
with identical sets for 500 requests. The separate native full scan
also gave 545 retained hits. Intervals use 20,000 paired draws of the
43 old source articles with seed 639. The same article can produce
multiple questions. The intervals do not capture variation across orders.

| Other groups at the end | Flat successes | H32 kept | Bound kept | Bound found at least one |
|---|---:|---:|---:|---:|
| Newer, 168 | 146 | 137 | 135 | 135 |
| Two records, 64 | 13 | 12 | 11 | 49 |
| Three records, 32 | 1 | 1 | 1 | 24 |
| Four records, 32 | 0 | 0 | 0 | 23 |

Even the flat scan rarely brought back a complete chain. All four-record
sets failed. This measures retrieval. No language model answered questions.

## Where the work went

| Index | Scores building | Scores searching all prefixes | Combined |
|---|---:|---:|---:|
| Flat | 0 | 222,038,016 | 222,038,016 |
| Time | 0 | 4,342,848 | 4,342,848 |
| Near | 4,051,886 | 4,342,848 | 8,394,734 |
| H32 | 427,856,222 | 3,796,992 | 431,653,214 |
| Cut | 427,856,222 | 3,712,443 | 431,568,665 |
| Same | 427,856,222 | 3,721,083 | 431,577,305 |
| Bound | 87,094,009 | 3,737,712 | 90,831,721 |
| Bound upper limit | 145,403,794 | 4,342,848 | 149,746,642 |

Time still pays for forming summaries. This table charges similarity
calls, including rescoring and link selection. It does not time every
method on one common path. A stream with far fewer queries could still
favor Flat. Indexing and searching also require substantial memory traffic.

Bound cumulative inserts and current prefix queries. Each cell gives
mean / p95 / maximum. Native time in microseconds excludes Python
dispatch. Cached data and the order of the calls affect it.

| Size | Write scores | Write µs | Lookup scores | Lookup µs |
|---:|---:|---:|---:|---:|
| 1,024 | 321 / 416 / 480 | 43 / 61 / 100 | 346 / 352 / 352 | 46 / 55 / 145 |
| 2,048 | 366 / 416 / 480 | 49 / 64 / 120 | 436 / 446 / 446 | 63 / 76 / 237 |
| 4,096 | 433 / 510 / 574 | 59 / 78 / 156 | 526 / 540 / 540 | 99 / 137 / 289 |
| 8,192 | 504 / 604 / 717 | 94 / 167 / 366 | 599 / 634 / 634 | 150 / 216 / 365 |
| 16,384 | 563 / 698 / 822 | 143 / 236 / 496 | 647 / 728 / 728 | 207 / 302 / 524 |
| 32,768 | 605 / 784 / 920 | 192 / 300 / 580 | 679 / 822 / 822 | 261 / 379 / 700 |
| 65,536 | 637 / 824 / 1,014 | 232 / 354 / 789 | 730 / 916 / 916 | 311 / 447 / 538 |
| 131,072 | 664 / 886 / 1,100 | 272 / 412 / 996 | 751 / 989 / 1,010 | 351 / 513 / 753 |

The native bounded insert timer summed to 35.62 s against 142.53 s in
the archived stock build. At the final size H32 with trace recording
averaged 226 µs, Same 198 µs and Bound 351 µs. Cut is a simulation,
with 1,810 truncated traces in total and 19 at the end. It has no
standalone latency. No end-to-end speed claim follows from these timings.

Writes examined 117,000,609 directed IDs and 14,850,562 cached neighbors,
made 343,286,383 queue checks, wrote 2,887,646 directed links and evicted
407,800. Queries examined 5,574,834 IDs and made 15,475,392 queue checks.
The [counter audit](../dev/e5_memory/cap_cost.py) records totals and maxima
including queue edits, visited flags and 559,321,560 logical persistent
bytes written. The final graph owns 504,501,392 bytes including 136,192 of
scratch. The 423,575,600-byte snapshot includes 402,653,184 bytes of
vectors and 9,919,384 of cached distances. Eight saves totaled 844,240,720
bytes and took 0.45 s on temporary memory-backed storage.

## Evidence and reproduction

[Qualification](../dev/e5_memory/cap_gate.py) passed 21 checks. Over 192
unique earlier windows Flat found 190, stock 189, Same 188 and Bound 186.
Each got only two with displaced targets. Synthetic probes checked actual
kernel calls, saturated replacement, cutoff boundaries, continuation after
reload and the visited structure beyond 65,536 operations. The live loop
including controls and snapshots took 45.80 s. Offline [replay](../dev/e5_memory/cap_replay.py)
took another 56.91 s. It verified 25,184 answers, 11,171,238 traced
scores and 4,990,068 directed cached scores across eight snapshots.
[Independent audit](../dev/e5_memory/cap_audit.py) checked edges, costs,
paired outcomes and the decision. The benchmark excludes offline validation.

[Binding](../dev/e5_memory/cap_index.py) · [Runner](../dev/e5_memory/cap_run.py) · [Scorer](../dev/e5_memory/cap_score.py)
· Verified 1 January 2027 · Tag `exp/00639`.
Build and graph `5847bcf9`, gate `e09b48e5`, execution `3f57b53b`,
scoring `81e1c9a8`, independent checks through `544ded0e`.
Requires the published F624 and F631 data, the pinned hnswlib 0.8.0
source archive and a compatible Linux AVX2 environment. GCC 13.3,
C++17 and contraction disabled here. No model updates or closed exam.

```sh
make -C llm-fundamentals/00639-e5-cap all OUT="$(mktemp -d)"
```
