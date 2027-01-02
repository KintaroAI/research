# F632 · Should one search follow two trees or search one tree more widely?

[Inspect the placements](/home/user/data/research/llm-fundamentals/exp_00632/001_dual/index.html) · [Evidence](/home/user/data/research/llm-fundamentals/exp_00632/001_dual/) · [Plan](../tasks/00620-e5-dual.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Two paths won on the original order. Scattering the same targets
reversed the result.** On the same 580 old questions solved by a
scan, Dual retained 381 against 325 for a wider chronological tree
and 291 for a wider similarity tree. After shuffling, Dual retained
127 and the wider similarity tree 211. Only 45 exact wins survived
all four placements with Dual. A favorable block of related material
can disguise poor performance when topics are interleaved.

## What changes

Use all the original windows, cues, online grouping and selection of
[F624](../00624-e5-growth/README.md). **Time** pairs the oldest two
unmatched nodes. **Near** pairs the oldest with its best match in a
buffer of 31. At each height the query scores waiting nodes and the
children of surviving parents, then keeps the highest scores at that
height. Both methods return four original windows. Earlier position
breaks ties.

* **Dual** runs both searches with the original widths. Keep 32 at
  heights three and up and 16 at heights two and one. Preserve the
  four winning float64 scores on each path. Merge those lists,
  deduplicate by address and take the best four. Charge repeated work.
* **WideTime** and **WideNear** keep up to 88 nodes high in one tree,
  then 102, 94, 85, 76, 67, 58, 49 or 40 nodes at height two according
  to increasing archive size and 47 at height one. One preset allocation
  per size. These controls have the same total comparisons and original
  window comparisons as Dual. A different width allocation might change
  quality.
* **Time** and **Near** alone are half-cost reference points. No
  query sees an article label, support, placement handle or future record.
  Distinct here means different original IDs. One observation contributes
  just one window to the archive.

The count for N=1,024 × 2^d is 704 + 188d comparisons in each
matched arm. Count every pending root at every height, plus two
children for every expanded parent. At the leaves this gives
30 + 2 × 47 = 124 for a wide arm. Dual uses 2 × (30 + 2 × 16)
including duplicate reads. These formulas apply at these sizes.
There is no padding with irrelevant scores. Widths bounded across
levels preserve logarithmic lookup at fixed dimension.

## How much can pooling recover?

Each column counts successes among questions on which a scan already
found the source. Of the 638 old questions, the number solved by the
scan itself falls with additional distractors. Because an exact top-four
target remains in the top four of any subset containing it, the Dual
endpoint count of 381 was already implied by F624's overlap. The new
evidence concerns the wider alternatives and placement changes.

| Windows | Exact hits | Time | Near | WideTime | WideNear | Dual | Work per matched arm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 632 | 604 | 627 | 632 | 632 | 630 | 704 |
| 2,048 | 631 | 547 | 611 | 615 | 631 | 627 | 892 |
| 4,096 | 628 | 473 | 578 | 584 | 617 | 611 | 1080 |
| 8,192 | 624 | 401 | 514 | 529 | 597 | 575 | 1268 |
| 16,384 | 616 | 354 | 417 | 453 | 545 | 524 | 1456 |
| 32,768 | 606 | 305 | 343 | 394 | 455 | 472 | 1644 |
| 65,536 | 596 | 296 | 269 | 357 | 366 | 425 | 1832 |
| 131,072 | 580 | 267 | 199 | 325 | 291 | 381 | 2020 |

At 1,024 through 16,384, WideNear matched or beat the dual search.
On the original order Dual overtook WideNear at 32,768. The last
four selections are always made by the same leaf scores.

| Endpoint | Kept / 580 | Total / 638 | Dual gains | Dual losses | Dual difference, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Time | 267 | 274 | 114 | 0 | +19.7 [+14.2, +25.5] |
| Near | 199 | 209 | 182 | 0 | +31.4 [+24.0, +38.8] |
| WideTime | 325 | 338 | 86 | 30 | +9.7 [+4.1, +15.4] |
| WideNear | 291 | 301 | 136 | 46 | +15.5 [+8.2, +22.5] |
| Dual | 381 | 396 | 0 | 0 | +0.0 [+0.0, +0.0] |

The original endpoint passed the paired criterion against both
wide controls. Intervals use 20,000 common draws of 43 articles,
seed 624, recalculating the denominator of successful exact queries
for each draw. The extra 15 total successes for Dual beyond its
381 are questions missed by the full scan. Those do not offset
losses in the retention test.

The separate 90% target requires 522. None of the tree variants
reached it. [HNSW width 32](../00631-e5-graph/README.md) reached
561 on this original placement at much lower **mean** search work
but with much more construction and no strict per-query limit.
Its performance after scattering these targets is still untested.

## Changing where the same questions point

* **Original** keeps all 192 old passages in the first 1,024.
* **Last** rotates the whole first block to the end.
* **Shuffle** permutes every window with seed 632.
* **Half** rotates the shuffled stream by 65,536. Every shuffled
  target changes halves, keeping most neighbors.

Rebuild each forest independently. The same 580 reference hits remain
correct under full search in every placement. Compare placement
columns within a row. The four transition counts compare the original
with the shuffled order only. Every counts questions kept in all four.
Ever counts those kept at least once.

| Route | Original | Last | Shuffle | Half | Both / lost / gained / neither against Shuffle | Every | Ever |
|---|---:|---:|---:|---:|---:|---:|---:|
| Time | 267 | 466 | 39 | 24 | 17 / 250 / 22 / 291 | 11 | 475 |
| Near | 199 | 371 | 103 | 107 | 35 / 164 / 68 / 313 | 21 | 457 |
| WideTime | 325 | 485 | 88 | 77 | 53 / 272 / 35 / 220 | 48 | 502 |
| WideNear | 291 | 409 | 211 | 195 | 112 / 179 / 99 / 190 | 75 | 502 |
| Dual | 381 | 521 | 127 | 122 | 83 / 298 / 44 / 155 | 45 | 543 |

**The robustness criterion failed.** Compared with one wide similarity
tree, Dual lost 84 net successes after shuffling and 73 after exchanging
the halves. For Dual, 298 original successes disappeared and 44 previously
missed questions became accessible in the shuffle. All 543 successes
ever accessible are a retrospective union. These four full indexes
are separate counterfactuals. No single route here recovered 543.

### One cue per target

Take the first of each old target's questions, leaving 171 of 192
with an exact hit. The same reversal survives this reduced weighting
of heavily queried passages.

| Route | Original | Last | Shuffle | Half | Both / lost / gained / neither against Shuffle | Every | Ever |
|---|---:|---:|---:|---:|---:|---:|---:|
| Time | 77 | 134 | 11 | 8 | 3 / 74 / 8 / 86 | 2 | 136 |
| Near | 59 | 114 | 31 | 35 | 11 / 48 / 20 / 92 | 7 | 131 |
| WideTime | 93 | 140 | 27 | 24 | 12 / 81 / 15 / 63 | 11 | 145 |
| WideNear | 89 | 122 | 61 | 57 | 34 / 55 / 27 / 55 | 25 | 146 |
| Dual | 107 | 152 | 39 | 39 | 24 / 83 / 15 / 49 | 14 | 155 |

The separate later panel has 146 exact successes among 168 requests.
WideNear led all tested tree methods there even in the original order.

| Route | Original | Last | Shuffle | Half | Both / lost / gained / neither against Shuffle | Every | Ever |
|---|---:|---:|---:|---:|---:|---:|---:|
| Time | 7 | 7 | 8 | 7 | 0 / 7 / 8 / 131 | 0 | 17 |
| Near | 28 | 23 | 35 | 28 | 7 / 21 / 28 / 90 | 2 | 67 |
| WideTime | 13 | 13 | 21 | 23 | 1 / 12 / 20 / 113 | 1 | 36 |
| WideNear | 50 | 43 | 57 | 47 | 24 / 26 / 33 / 63 | 11 | 99 |
| Dual | 34 | 27 | 41 | 33 | 9 / 25 / 32 / 80 | 3 | 76 |

### Does being newer explain the difference?

Follow each of the 580 original exact wins from its earlier to its
later position in the shuffled half exchange. A direct hit starts
as a waiting original, visible without any successful parent selection.

| Method | Earlier to later gains | Losses | Later difference in points [95% interval] | Direct hits, first / last / shuffle / half |
|---|---:|---:|---:|---:|
| Time | 24 | 3 | +3.6 [+1.0, +6.9] | 0 / 25 / 0 / 0 |
| Near | 57 | 53 | +0.7 [-5.1, +7.1] | 0 / 26 / 0 / 0 |
| WideTime | 20 | 1 | +3.3 [+1.0, +6.2] | 0 / 25 / 0 / 0 |
| WideNear | 61 | 55 | +1.0 [-4.1, +6.9] | 0 / 26 / 0 / 0 |
| Dual | 62 | 53 | +1.6 [-3.6, +6.9] | 0 / 28 / 0 / 0 |

Moving the first block intact to the end raised Dual from 381 to
521. Only 28 of those 521 came from direct exposure. On dispersed
targets, exchanging halves gained just nine net successes for
Dual and six for WideNear. The remaining effects can include local
grouping, higher-level pending roots and alignment of merges.
These tests do not isolate chronological age alone. They do rule out
changes in the underlying vector scores as the cause of the swing.

### Multi-source evidence

Complete / any support on the original placement. The 128 requests
come from the F624 MuSiQue subset. A source missed by the scan
can occasionally win within a smaller candidate pool.

| Route | Two sources / 64 | Three / 32 | Four / 32 |
|---|---:|---:|---:|
| Flat | 13 / 59 | 1 / 26 | 0 / 25 |
| Time | 9 / 37 | 2 / 20 | 0 / 14 |
| Near | 5 / 31 | 2 / 16 | 0 / 12 |
| WideTime | 11 / 42 | 2 / 22 | 0 / 16 |
| WideNear | 9 / 37 | 2 / 21 | 0 / 14 |
| Dual | 11 / 49 | 3 / 19 | 0 / 20 |

## Work on all 934 final requests in original order

| Route | Vector comparisons | Child pointers | Gross / mean distinct originals | Median / p95 ms | Construction dots | Occupied MB |
|---|---:|---:|---:|---:|---:|---:|
| Time | 1010 | 644 | 62 / 62.0 | 2.68 / 3.16 | 0 | 812.56 |
| Near | 1010 | 644 | 62 / 62.0 | 2.61 / 3.21 | 4,051,886 | 812.56 |
| WideTime | 2020 | 1654 | 124 / 124.0 | 5.45 / 6.23 | 0 | 812.56 |
| WideNear | 2020 | 1654 | 124 / 124.0 | 5.77 / 6.65 | 4,051,886 | 812.56 |
| Dual | 2020 | 1288 | 124 / 100.0 | 5.31 / 6.30 | 4,051,886 | 1625.12 |

Dual scored about 24 original addresses twice on each request.
Every starting root and every followed child contributes one vector
comparison. Each insertion appends at most one new parent per height.
Building either tree takes 130,706 merges. Keeping both doubles this
work. The time path requires no partner dot products. The projected
storage with a single shared leaf table is 1,218,270,336 bytes. The
actual two forests were separate. Times include traversal, terminal
selection, leaf bookkeeping and the merge of the winning lists
(median fusion 30 µs). They exclude logging, validation, mapping back
to canonical IDs and embedding. They are CPU observations during a
period of shared host activity. Match the vector counts for the
experimental comparison.

## Checks and reproduction

Use one deterministic CPU stream per placement. The 19
[admission checks](../dev/e5_memory/dual_gate.py) reproduced all
F624 first-cue choices and exhaustive scoring. Out of 192 targets
Time, Near, WideTime, WideNear and Dual respectively got 180, 185,
190, 190 and 188 correct. Displacing to another article gave one,
two, two, two and two, clearing the 80% minimum and 5% maximum.
Synthetic tied fixtures covered all eight budgets. The original
first attempt at the suite stopped during disk-bound SQLite tests.
The full suite and qualification completed using a temporary
in-memory filesystem. No trial or condition changed.

[Exact scans](../dev/e5_memory/dual_placement.py) verified all 934
endpoint requests, the placement inverses and unchanged full rankings.
The smallest fourth-to-fifth difference was 3.65 × 10⁻⁶. There were
no ties or changes in the top four. [Live search](../dev/e5_memory/dual.py)
ran every policy in rotating order. The [runner](../dev/e5_memory/dual_run.py)
checked all original narrow cuts against F624, then checked immutable
prefix seals and all merge choices after subsequent writes. Precomputed
answers entered checks only.

A [separate implementation](../dev/e5_memory/dual_replay.py) recovered
past roots, scores, candidates, visibility and search charges from the
final node arrays in memory. It rescored the union of all leaves as
a check on merging only the top fours. The [scorer](../dev/e5_memory/dual_score.py)
records every placement transition. An [independent audit](../dev/e5_memory/dual_audit.py)
recounts the primary result and work. Each policy answered 9,098
requests across placements and prefixes. After the first wrapper returned
status 143 with a complete replay file, a fresh end-to-end run exited
cleanly and matched all 9,098 searches in every recorded field except
timings. A second recount also verified the sets of retained, lost and
newly accessible targets for each placement. No language model, training,
new data split or closed exam. A single shuffle and its dependent
rotation do not establish generalization over archives.

Verified 1 January 2027 · Tag `exp/00632`. Plan `26a56ebc`,
retrieval `ba163074`, placement and replay `364894d5`, scoring `c3d02670`.
Use the archived F624 inputs. The saved files contain the returned
IDs, scores, scored original addresses, writes, root lists, widths
and node hashes. Rebuild the forests deterministically for full replay.

```sh
make -C llm-fundamentals/00632-e5-dual all OUT="$(mktemp -d)"
```
