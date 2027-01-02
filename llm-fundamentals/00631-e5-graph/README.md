# F631 · What does indexed RAG cost on a growing archive?

[Explore search and insertion costs](/home/user/data/research/llm-fundamentals/exp_00631/001_graph/index.html) · [Raw results and snapshots](/home/user/data/research/llm-fundamentals/exp_00631/001_graph/) · [Plan](../tasks/00619-e5-graph.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The index passed.** At 131,072 passages, HNSW with search width
32 retained **561 of 580** previously correct old lookups (96.7%).
It took 739 comparisons on average across all requests. The two
trees used 1,010 each and retained 267 and 199. But the graph needed
428 million comparisons to build. For this stream of many writes
and relatively few searches, the complete scan still did less
total similarity work. Keep the graph as the indexed reference.

## Top four describes the output

A full scan computes a similarity to **every** visible vector. Keeping
the best four in a heap uses O(N log 4) comparisons of these scores.
Selection can also be linear. Asking once per arriving item therefore
still costs O(N²) similarity evaluations over the stream, at fixed
dimension. An index changes which records get scored in the first place.

Here the HNSW index stores each original vector, with links to
neighbors and sparse higher levels for navigation. During insertion
the index searches for neighbors, tests candidate diversity and may
rewrite links in older observations. During lookup it starts high,
follows promising links and explores a frontier at the base. Two
similar records may have a common neighbor. There are no fixed
disjoint buckets. The search width governs the set of retained
candidates, with no fixed limit on the number of scores computed.

[Time and Near](../00624-e5-growth/README.md) travel through binary
summaries with immutable child links. Both have a hard upper bound
on comparisons per level. HNSW stores original vectors at its nodes
and no summary of a region. All three methods return up to four
originals for a possible downstream reader. This experiment ends at
retrieval. It never reads a closed exam or asks a language model.

## Controlled comparison

Use the frozen [F624 stream](../dev/e5_memory/growth_data.py), 131,072
distinct 120-WordPiece windows at most, in the original order.
All arms see the same unit-normalized E5-base-v2 embeddings and same
queries. The first block includes all 192 old SQuAD targets, tested by
638 questions, and the sources of 128 MuSiQue questions. A further 168
single-passage requests appear only after the last insertion. These
placement groups differ in difficulty and source as well as age.

Append serially with [hnswlib 0.8.0](https://pypi.org/project/hnswlib/0.8.0/),
M=16, construction width 200, seed 624. Reserve capacity 131,072.
Compare search widths 16, **32** (primary), 64 and 128, in rotating
order, on the same graph. Native float32 inner products, no exact
rerank. Each width returns four. No cue, label or future example enters
construction. F624 rankings, comparisons and timings come from the
original run. The new native full scan is an additional endpoint
precision and timing check. Exclude all embedding and model costs.

## Measured growth

The reference column counts successful exact top-four searches over
638 old questions. Kept requires finding the same source on a question
that the reference solved. Gained counts a success on a previously
missed question. Work columns count distance evaluations **per operation**.
Query means include every visible request at that prefix. The write
mean includes all insertions so far. The base graph is level zero.

| Windows | Exact hits | H32 kept | H32 gained | H32 dots / query | Single tree dots / query | HNSW dots / insert | Max index level |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 632 | 631 | 0 | 370.0 | 352 | 876.3 | 3 |
| 2,048 | 631 | 630 | 0 | 471.8 | 446 | 1,226.2 | 3 |
| 4,096 | 628 | 626 | 0 | 552.5 | 540 | 1,644.4 | 3 |
| 8,192 | 624 | 623 | 0 | 598.7 | 634 | 2,081.7 | 3 |
| 16,384 | 616 | 613 | 0 | 644.4 | 728 | 2,482.4 | 3 |
| 32,768 | 606 | 596 | 0 | 684.1 | 822 | 2,806.3 | 3 |
| 65,536 | 596 | 580 | 0 | 734.0 | 916 | 3,067.0 | 4 |
| 131,072 | 580 | 561 | 1 | 739.3 | 1010 | 3,264.3 | 4 |

Over seven doublings mean search work doubled and the indexing
work per record rose by a factor of 3.72. A fixed search width
did not enforce a hard cap. These eight measurements cannot prove
logarithmic lookup or O(N log N) total maintenance.

## Results at 131,072

| Method | Kept / 580 | Total / 638 | Lost | Gained | Kept % [95% interval] | Exact top-four overlap / 3,736 | Same top four / 934 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 580 | 580 | 0 | 0 | 100.0 [100.0, 100.0] | 3736 | 934 |
| Time | 267 | 274 | 313 | 7 | 46.0 [38.1, 53.4] | 548 | 0 |
| Near | 199 | 209 | 381 | 10 | 34.3 [27.3, 41.1] | 691 | 2 |
| H16 | 520 | 521 | 60 | 1 | 89.7 [86.1, 92.7] | 3293 | 671 |
| H32 | 561 | 562 | 19 | 1 | 96.7 [94.6, 98.6] | 3526 | 787 |
| H64 | 571 | 571 | 9 | 0 | 98.4 [97.4, 99.4] | 3641 | 860 |
| H128 | 576 | 576 | 4 | 0 | 99.3 [98.5, 100.0] | 3698 | 905 |
| Native | 580 | 580 | 0 | 0 | 100.0 [100.0, 100.0] | 3736 | 934 |

The first five numerical columns use the old questions only. The
last two include all 934, regardless of whether a reference answer
was correct. Native and Flat returned the same four addresses as
sets throughout this endpoint. Changing floating point precision
does not explain the graph's loss. H32 retained 179 distinct old
targets, with 750 evaluations per old request.

The primary requirement was at least 522 of 580 and fewer than 65,536
comparisons on average. The separate comparison to a tree required
at most 1,010 on average. Both passed. H32 gained 300 old hits and
lost six versus Time, and gained 364 and lost two versus Near among
those 580. Paired 95% intervals on retention differences were
+43.0 to +59.1 and +56.1 to +69.1 percentage points, respectively.
Use 20,000 whole-article resamples of 43 articles with seed 624.
These intervals cover neither new archives nor changes in the graph seed.

H16 missed the target by two. H64 bought ten more correct hits
than H32 and H128 bought 15. All are descriptive search widths.
The three right columns below give complete / any evidence for
two, three and four required sources.

| Method | Later kept / 146 | Later total / 168 | Two supports / 64 | Three / 32 | Four / 32 |
|---|---:|---:|---:|---:|---:|
| Flat | 146 | 146 | 13 / 59 | 1 / 26 | 0 / 25 |
| Time | 7 | 7 | 9 / 37 | 2 / 20 | 0 / 14 |
| Near | 28 | 31 | 5 / 31 | 2 / 16 | 0 / 12 |
| H16 | 133 | 133 | 11 / 48 | 1 / 22 | 0 / 21 |
| H32 | 137 | 137 | 12 / 52 | 1 / 23 | 0 / 22 |
| H64 | 141 | 141 | 12 / 53 | 1 / 26 | 0 / 23 |
| H128 | 142 | 142 | 12 / 57 | 1 / 26 | 0 / 24 |
| Native | 146 | 146 | 13 / 59 | 1 / 26 | 0 / 25 |

H32 also retained 137 of 146 later successes. Even exact search
found every source in only 14 of 128 multi-step cases. Increasing
search accuracy alone will not reliably recover these chains. Test
[following a reference](../00626-e5-links/README.md) with indexed
access in a large pool. Keep separate credit for finding one fact
and connecting all facts.

## A cheap read can require an expensive write

| Operation | Mean | Median | p95 | Max | Median / p95 µs | Below or at tree work / 934 |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 131,072.0 | 131,072.0 | 131,072.0 | 131,072 | 83,057.0 / 84,451.7 | 0 |
| Time | 1,010.0 | 1,010.0 | 1,010.0 | 1,010 | 3,205.8 / 3,294.6 | 934 |
| Near | 1,010.0 | 1,010.0 | 1,010.0 | 1,010 | 3,054.8 / 3,347.0 | 934 |
| H16 | 473.0 | 455.5 | 614.3 | 1,010 | 102.5 / 233.9 | 934 |
| H32 | 739.3 | 723.5 | 910.0 | 1,399 | 157.3 / 365.5 | 915 |
| H64 | 1,224.0 | 1,220.0 | 1,440.0 | 2,191 | 323.6 / 609.3 | 39 |
| H128 | 2,118.3 | 2,117.5 | 2,511.7 | 3,072 | 663.5 / 1,109.0 | 0 |
| Native | 131,072.0 | 131,072.0 | 131,072.0 | 131,072 | 21,604.2 / 24,780.9 | — |
| writes | 3,264.3 | 3,156.0 | 4,893.0 | 10,358 | 1,079.2 / 1,603.1 | — |

H32 exceeded tree work on 19 of 934 lookups. HNSW construction took
142.53 seconds of timed additions. They include graph repair and
diversity tests. A zero in the next table means zero vector-to-vector
similarity calls for that operation. Appending originals, averaging
summaries, writing pointers and updating arrays still cost time.

| Method | All insert comparisons | All actual search comparisons | Combined | Projected total at one full-size search per write |
|---|---:|---:|---:|---:|
| Flat | 0 | 222,038,016 | 222,038,016 | 17,179,869,184 |
| Time | 0 | 4,342,848 | 4,342,848 | 132,382,720 |
| Near | 4,051,886 | 4,342,848 | 8,394,734 | 136,434,606 |
| H16 | 427,856,222 | 2,435,150 | 430,291,372 | 489,847,384 |
| H32 | 427,856,222 | 3,796,992 | 431,653,214 | 524,758,846 |
| H64 | 427,856,222 | 6,153,498 | 434,009,720 | 588,282,596 |
| H128 | 427,856,222 | 10,064,125 | 437,920,347 | 705,507,976 |

The actual columns accumulate every write once and all 6,296 searches
at their observed sizes. The last column is a different scenario.
It charges the same build and projects 131,072 lookups at the **final**
mean, without assuming a prefix-by-prefix query schedule. The width
variants reuse one graph. Charge its full build to each alternative.
No arm is billed for independent verification, disk snapshots or
other arms' query traffic.

With this observed mix H32 required 1.94 times the comparisons of
Flat. For a freshly built full-size archive, H32 would repay its
build after roughly 3,283 full-size requests at the final mean
(427,856,222 divided by 131,072 − 739.3). This is a similarity-count
estimate only. An implementation bottleneck can change wall time.

The final graph serialized to 422,123,668 bytes, including
402,653,184 vector bytes. All eight historical copies totaled
840,960,304 bytes and took .416 seconds to write locally, excluding
hashing and archival transfer. Process peak rose from 846 MB with
input buffers to 1,284 MB. The two F624 trees each used 812,558,912
bytes of occupied vector and metadata rows and can reference an old
prefix by its short root list. An HNSW snapshot includes changed links.
This study used complete historical copies. A rolling graph with only
its latest state would require a separate strategy for old versions.

## Qualification and reproducibility

The [pinned build](../dev/e5_memory/graph_build.py) compiles an
[inner-product wrapper](../dev/e5_memory/graph_counter.hpp) over
unmodified headers. The [synthetic probe](../dev/e5_memory/graph_probe.cpp)
adds an independent counter inside a separate copy of the actual AVX2
kernel. All 512 insertions and 49 queries matched stock calls and
rankings, 300,651 insert comparisons and 21,152 query comparisons.
One stored vector took two evaluations to search. Counting only
visited candidates or using the default statistics misses work.

[Qualification](../dev/e5_memory/graph_gate.py) checked known, missing,
tied and displaced targets, changing suffixes, past snapshots, the
F624 input hashes and all task groups. On the 192 first cues, H32
got 189 intact versus two with the source rotated to another article.
Full search got 190 versus two. Required ≥80% and ≤5%. It passed all
15 checks. [Replay](../dev/e5_memory/graph_run.py) repeated all
25,184 width-specific searches including their scores and costs from
eight saved indexes. [A separate audit](../dev/e5_memory/graph_audit.py)
checked vector contents and link bounds, recomputed returned distances
in the AVX accumulation order and bounded the maximum
float64 discrepancy at 2.07 × 10⁻⁷. It verified
all outcome groups, cost projections and paired article intervals.

Measured on one virtual AMD EPYC 7702P CPU thread with GCC 13.3,
C++17, AVX2, contraction disabled. Graph times include native search
and unpacking the four results. Python dispatch and validation are
outside that timer. F624 measurements include Python traversal or
NumPy scanning in their own process. Repeated queries warm the cache.
Treat these latency observations as implementation-specific.

[Native code](../dev/e5_memory/graph_index.cpp) · [Python binding](../dev/e5_memory/graph_index.py) · [Scorer](../dev/e5_memory/graph_score.py)
· Verified 1 January 2027 · Tag `exp/00631`.
Search `afa69994`, native build `de8f1098`, scorer `7cb197f3`, audit `6e30315f`.
Reproduce with F624 available on a compatible Linux x86-64 host.
Use the archived source tarball or download it from the linked release.
The build verifies its pinned SHA-256 before extracting.

```sh
make -C llm-fundamentals/00631-e5-graph all OUT="$(mktemp -d)"
```
