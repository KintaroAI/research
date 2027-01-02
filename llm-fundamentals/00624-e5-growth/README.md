# F624 · Can a growing memory find an old passage at logarithmic cost?

[Explore eight archive sizes](/home/user/data/research/llm-fundamentals/exp_00624/002_disjoint/index.html) · [Results and node tables](/home/user/data/research/llm-fundamentals/exp_00624/002_disjoint/) · [Plan](../tasks/00612-e5-growth.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Logarithmic search worked. Retention failed.** Each doubling added
94 vector comparisons. At 131,072 windows, search took about 3 ms
against 83 ms for the local exact scan. Chronological pairing retained
267 of 580 exact hits and similarity pairing retained 199. The target
required 522. Reopening a saved forest reproduced the old lookup even
when searching the current forest lost the same information.

Verified 1 January 2027. Tag `exp/00624`, preflight and execution at
`ac875795`. CPU only, frozen E5-base-v2, one stream, seed 624. The
experiment tests search over stored observations. There is no parameter
learning, answer model, attention-speed claim or closed exam.

## How the tree grows

1. Append one visible 768-dimensional window to the leaf buffer.
   Each height can hold 31 unpaired roots. When a 32nd arrives,
   close a branch combining the oldest with the second oldest
   (**Time**) or its nearest cosine neighbor among the 31 others
   (**Near**). Break ties by arrival.
2. Save the normalized sum, both pointers, earliest original address
   and creation time. Add the parent to the next height. Never change
   a closed branch. Unpaired roots at all heights cover the archive
   exactly once. A short list of root IDs preserves an old version.
3. Descend from the highest occupied level. Score the pending roots
   and the two children of each retained parent. Keep up to 32 nodes
   at heights three and above, 16 at heights two and one as in
   [F623 Late](../00623-e5-budget/README.md), and the top four original
   windows at height zero. Break ties by earliest original position.
   Compare scores only at the same height. Exact search scores all
   original vectors, with the same tie rule.

**Work bound.** Each node at height h covers 2^h distinct originals.
There are at most floor(log₂ N)+1 occupied heights. No level scores
more than 31+64 vectors. An insertion creates at most one parent
per height. Near scores 31 potential partners per merge. Total merges
are below N, so neighbor comparisons per write are amortized constant.
Search is O(log N) at fixed width and dimension. One search per write
takes O(N log N) total vector work. Storage is O(N) plus any saved
root lists. The [implementation](../dev/e5_memory/growth.py) appends
128-row pages. A Python list resize can copy page pointers, so this
bound on comparisons does not guarantee a worst-case time per write.
The implementation uses no prefix-wide reorder or rebuild.

## The same 638 old questions as memory grows

All 192 target windows are in the first 1,024 entries. Flat counts
questions whose original window survived exact top four. Each tree
column shows **retained flat successes / total successful returns**.
A new win can hide a lost reference success.

| Windows | Flat /638 | Time | Near | Dots per tree | Median lookup ms, flat / Time / Near |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 632 | 604 / 605 | 627 / 627 | 352 | .53 / .83 / .82 |
| 2,048 | 631 | 547 / 551 | 611 / 611 | 446 | 1.06 / 1.09 / 1.09 |
| 4,096 | 628 | 473 / 477 | 578 / 579 | 540 | 2.48 / 1.49 / 1.49 |
| 8,192 | 624 | 401 / 403 | 514 / 517 | 634 | 5.32 / 1.99 / 1.87 |
| 16,384 | 616 | 354 / 358 | 417 / 421 | 728 | 10.66 / 2.32 / 2.16 |
| 32,768 | 606 | 305 / 310 | 343 / 350 | 822 | 21.07 / 2.49 / 2.39 |
| 65,536 | 596 | 296 / 303 | 269 / 279 | 916 | 42.30 / 2.91 / 2.77 |
| 131,072 | 580 | 267 / 274 | 199 / 209 | 1,010 | 83.06 / 3.21 / 3.06 |

Times include all questions at that size, with a warmed CPU cache of
embeddings in RAM and rotated method order. The page can filter to the
old panel only. Final p95 was 84.45 / 3.30 / 3.35 ms. The scan uses
float64 accumulation and partial top-four selection. These times exclude
embedding, disk access, reader costs and the independent audit. They
cannot predict the speed of a GPU or a specialized retrieval library.

The endpoint had **181 distinct targets** among the 580 flat hits,
above the required 100. Time retained 46.0% [38.1, 53.4] and Near
34.3% [27.3, 41.1]. Near minus Time was −11.7 percentage points
[−22.6, −0.6]. The difference in total retrieval over 638 had a
wider interpretation at −10.2 points [−20.9, +0.6]. These paired
95% intervals use 20,000 whole-article resamples over 43 SQuAD
articles, seed 624. They do not cover other streams, placements or
the shared distractor pool.

## Which branches were lost?

On the 580 endpoint hits, 85 survived in both trees, 182 in Time
alone, 114 in Near alone and 199 in neither. Even a perfect choice
between these two paths covers only 381/580. This is a coverage bound,
without an actual combined ranking or charge for both searches.

| First lost flat hit | Time /313 | Near /381 |
|---|---:|---:|
| Heights 10–12, 1,024–4,096 descendants | 7 | 36 |
| Heights 8–9, 256–512 descendants | 95 | 244 |
| Heights 5–7, 32–128 descendants | 185 | 91 |
| Heights 2–4, 4–16 descendants | 26 | 10 |
| Pair or final ranking | 0 | 0 |

Here each address is one window. A true flat winner always wins
within any subset containing it. This differs from F623's multi-window
sessions. Widening the last pair choice alone cannot repair these
misses. Immutable summaries and byte-identical originals still allow
a new competing branch to change the path. In the final doubling Time
lost 32 and regained three old questions. Near lost 71 and gained one.

## The placement matters

Every early target came from one block. At height nine its windows
occupied two Time branches but reached 19 Near branches. With the
first cue per window, Time retained 77 and Near 59 of 171 old flat
successes. With 24 other test targets placed in each doubling, the
ordering reversed. Time kept **7** and Near **28** of 146 newer
flat successes. The newer panel had 168 cues, with totals of seven
and 31. Target difficulty, grouping and age change together. No
general chronological advantage follows from the oldest block.
Repeat with varied placements and equal work for both search paths.

## Inputs and checks

The [stream builder](../dev/e5_memory/growth_data.py) combines
24,576 F619 SQuAD, 24,626 F615 MuSiQue and 81,870 F615 LongMemEval
windows. All 131,072 unprefixed WordPiece hashes are distinct. These
are constructed archives. Search returns window IDs, without packaging
the original sessions. Each candidate retains its original vector and
a provenance row. No support labels or questions enter insertion.

At 131,072 the two-hop MuSiQue subset had all / any of 13 / 59 for
flat, 9 / 37 for Time and 5 / 31 for Near out of 64. On three hops
it was 1 / 26, 2 / 20 and 2 / 16 of 32. On four hops it was 0 / 25,
0 / 14 and 0 / 12 of 32. The 352 references share 242 support windows.
The very low exact baseline precludes a meaningful multi-hop retention
claim. Keep the supplied pools for the upcoming link test.

**Blocked first preflight.** The [initial control](/home/user/data/research/llm-fundamentals/exp_00624/001_growth/blocked.json)
shifted targets by one position. 149 of 192 swaps stayed in the
same article and accounted for all 69 false hits. Lab scale624 stopped.
Before comparing any trees we committed an article-disjoint control
and retained the original thresholds. Lab scale624b reproduced those
counts. At 1,024 entries, 190/192 correct targets and 2/192 disjoint
rotations hit. Across all other-article assignments, 132/35,542 hit.
An independent full sort agreed. All 28 revised admission checks passed.

The [audit](../dev/e5_memory/growth_audit.py) reconstructed each merge,
its eligible partners, height, arrival, parent and child IDs. It verified
all 18,888 rankings on 6,296 requests, including full sort of every
flat lookup. Full opening matched exact search at every size for a
fixed cue. Old root handles reproduced the same query after all writes.
All prior node hashes matched. Tests included 25 tied and ragged prefixes,
four real prefixes per tree, deliberate mutation and removing required
evidence from each subgroup. CUDA tests passed before and after. The
offline explorer passed five viewport checks.

## Insertion and storage

| Method | Median / p95 / max µs per insert | Total seconds | Neighbor dots |
|---|---:|---:|---:|
| Time | 17.2 / 59.6 / 379.1 | 2.68 | 0 |
| Near | 74.2 / 292.8 / 943.9 | 10.60 | 4,051,886 |

Each tree performed 130,706 merges, at most 12 per write. Near scored
at most 372 neighbors on one write. There were 261,778 nodes including
the leaves, occupying 812,558,912 bytes of vectors and metadata or
814,092,288 bytes including page slack. The flat vector table alone
uses 402,653,184 bytes. Excludes Python objects, source text, offline
diagnostic tables, historical handles and temporary query buffers.

## Reproduce

With the topic environment, archived F615/F619 inputs and pinned
public sources, use a fresh local output and copy finished artifacts
to the data folder. The [Makefile](Makefile) includes qualification,
the stream, independent replay, [scoring](../dev/e5_memory/growth_score.py),
[descriptive overlap](diagnostics.py) and the page.

```sh
fresh="$(mktemp -d)"
make -C llm-fundamentals/00624-e5-growth all OUT="$fresh"
```

The stream and panel hashes must match the qualification. Inspect
`summary.json`, `cost.json`, `replay.json` and `overlap.json` separately.
Keep the encoder fixed. See [F623](../00623-e5-budget/README.md) for
a test focused on session ranking and the [suite](../../MEMORY_EVAL.md)
for the public baselines.
