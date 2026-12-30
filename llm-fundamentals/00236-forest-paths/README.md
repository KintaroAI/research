# F236 · Four paths per head nearly recovered the missing names

**Passed the 32-path test on scattered prompts**
· [Protocol](../tasks/00224-forest-paths.md)
· [Archive and descent](../dev/path_attention.py)
· [Study](../dev/forest_paths.py) · [Tests](../dev/test_forest_paths.py)
· [Independent audit](../dev/audit236.py) · Source `dece5228`
· `exp/00236` · [Results](/home/user/data/research/llm-fundamentals/exp_00236/001_paths/verified.json)

**Searching four paths per head gave 108 of 128 far pairs
on both starts.** The fixed tree got 85 and 87. Dense got 109
and 114. The registered comparison used 32 paths, recovering
109 and 110. Shifting the starting addresses at identical search
cost reduced this to 87 and 88. The four-path variant needs a
dedicated test of speed and transfer.

## How the query gets back to the original keys

Use [F230 Recent](../00230-forest-frontier/README.md) in all
layers of the two frozen F157 models. Each query sees its current
causal 128-byte block and the previous one in layers 1–3, four
in layer 4. It also sees a disjoint chronological cover of
everything older. Each pooled entry represents a power of two
consecutive keys and values. The address is the starting byte
and the depth. Completed entries never change during this read.

In the last layer each attention head can split individual
entries. Open both children, keep the sibling and follow the
higher scoring child until both children are original entries.
Use the entire resulting cover in a single softmax with log
group sizes added. Three splits along an eight-byte path could
leave this partition. No old byte gets a second vote.

```text
[abcdefgh]  →  [abcd][efgh]  →  [abcd][ef][gh]  →  [abcd][e][f][gh]
```

Every step reads a stored child. All levels are built once per
last-layer input. This is a finer choice than the whole-node
reopening tested on recorded head outputs in
[F229](../00229-forest-replay/README.md).

## Access and controls

Use all 128 far cases of [F228](../00228-fold-scatter/README.md)
on the RTX 3090, 8,192-byte contexts, FP32. The first spelling
appears at a variable location in ordinary text. A win requires
the model to prefer both matching completions when the first
spelling changes. Sum probabilities in log space over all bytes
of each candidate conditioned on the bytes so far. The first
three layers process every position. In layer four, positions
are independent once its inputs are fixed. We evaluate only
the final-layer outputs needed for scoring.

* **Base** uses the Recent read directly.
* **Key** starts 4, 16 or 32 disjoint paths per head among pooled
  entries. Rank by the unweighted query dot mean key. At each
  split follow the child with the larger dot product. Break ties
  to the left. Attention always includes log counts.
* **Shift** at 32 starts moves every Key choice by half its
  128-entry node, wrapping within that node, then descends by
  the same rule. Every starting width and split count stays fixed.
* **Near** starts at the 32 newest pooled entries and follows the
  newer child. It can use a different number of dots.
* **Given** uses the known earlier address to split every pooled
  entry intersecting the first spelling down to the spelling's
  original tokens. This is a privileged diagnosis.
* **Full** reads all original keys in layer four. This is a
  quadratic fallback if used at every position. Compare also to
  the historical all-layer Dense control in F228.

## Choices and probability

The pooled subset has 46 stories. At least one query needed an
entry combining multiple keys to see the entire earlier spelling
in Base. The other 82 stories had direct access throughout.
The last column shows mean bits per correct complete spelling.
Lower is better.

| Start | Reader | Wins /128 | Pooled /46 | Won / lost vs Base | Bits |
|---|---|---:|---:|---:|---:|
| 1461 | Base | 85 | 12 | 0 / 0 | 5.882 |
| 1461 | Key4 | 108 | 35 | 23 / 0 | 4.650 |
| 1461 | Key16 | 110 | 37 | 26 / 1 | 4.611 |
| 1461 | Key32 | 109 | 36 | 25 / 1 | 4.612 |
| 1461 | Shift | 87 | 14 | 2 / 0 | 5.794 |
| 1461 | Near | 89 | 15 | 4 / 0 | 5.599 |
| 1461 | Given | 112 | 39 | 27 / 0 | 4.467 |
| 1461 | Full | 102 | 34 | 23 / 6 | 4.660 |
| 1461 | Dense | 109 | 36 | 26 / 2 | 4.670 |
| 1462 | Base | 87 | 14 | 0 / 0 | 5.683 |
| 1462 | Key4 | 108 | 36 | 23 / 2 | 4.435 |
| 1462 | Key16 | 110 | 39 | 26 / 3 | 4.329 |
| 1462 | Key32 | 110 | 39 | 26 / 3 | 4.341 |
| 1462 | Shift | 88 | 15 | 1 / 0 | 5.654 |
| 1462 | Near | 92 | 19 | 6 / 1 | 5.339 |
| 1462 | Given | 114 | 41 | 27 / 0 | 4.155 |
| 1462 | Full | 107 | 36 | 23 / 3 | 4.421 |
| 1462 | Dense | 114 | 38 | 29 / 2 | 4.114 |

Key32 gained 18.75 and 17.97 percentage points over Base.
The paired 95% intervals were [+11.7, +26.6] and [+10.9,
+25.8]. Against Shift, gains of 17.19 points on both starts
had intervals [+10.9, +24.2] and [+10.2, +25.0]. Both comparisons
cleared the five-point margin, the lower bounds exceeded zero
and the matching completion cost fell. Use 5,000 resamples of
whole stories with seed 236. These are reused open cases.

The first 4 paths contributed much of this benefit. At four
paths on the 46 pooled stories, at least one head in some prompt
variant exposed every byte of the name before the first answer
byte on 14 and 13 stories. At any answer step this rose to 29
and 27. For 32 paths those figures were 30 and 29 initially and
33 on both starts eventually. A whole name in one head is a
stringent test. One distinctive letter, different letters in
different heads, intermediate states and access to nearby words
can also affect the choice. Whole-name wins do not prove
verbatim recovery by a particular path.

## Attention work

Means over the actual answer queries and heads. Dots count
scored keys, including pooled parents later discarded. Live
counts only the final cover. Padded dots include computing
both children at inactive steps of the parallel implementation.
For Given and Full the direct address or full list is supplied.
Their rows count the corresponding direct reads alone.

| Reader | Dots 1461 / 1462 | Live 1461 / 1462 | Padded dots |
|---|---|---|---:|
| Base | 1,293 / 1,293 | 1,293 / 1,293 | 1,330 |
| Key4 | 1,309 / 1,310 | 1,301 / 1,301 | 1,378 |
| Key16 | 1,361 / 1,363 | 1,327 / 1,328 | 1,522 |
| Key32 | 1,433 / 1,439 | 1,363 / 1,366 | 1,714 |
| Shift | 1,433 / 1,439 | 1,363 / 1,366 | 1,714 |
| Near | 1,413 / 1,413 | 1,353 / 1,353 | 1,714 |
| Given | 1,294 / 1,294 | 1,294 / 1,294 | 1,331 |
| Full | 4,932 / 4,932 | 4,932 / 4,932 | 5,588 |

For n positions the initial cover has O(log n) entries at fixed
block size. A constant number of top choices can be found using
that many linear scans. Each path scores two children per level,
growing the cover by one. A bounded number of paths adds O(log n)
work per query. At fixed width this gives O(n log n) total
attention. A full read for every query would be quadratic.
The implementation uses PyTorch top-k and indexed loads. These
costs, selection, normalization and cache traffic are additional
to the dot counts. We have not timed all-token inference here.

The materialized last-layer archive for one 8K input contains
16,256 vector pairs per head across seven levels. With four
64-dimensional heads, FP32 keys and values take 31.75 MiB.
This excludes source projections and temporary gathers. Keeping
the archive permits arbitrary descent. [F232's small active
cache](../00232-forest-stream/README.md) alone cannot do that.

## Checks and reproduction

Use four separate far pilots. Base and Full matched the native
readers within 0.000045 and 0.000030 bits respectively. The
largest error across 64 direct FP64 attention checks was
6.66e−7. Every checked partition covered its prefix exactly
once. Altering unseen bytes did not change any scored prefix
logit. The latest visible byte affected both starts. A fresh
load and independent log-probability reduction rechecked all
scores and a separate audit recounted the primary decision.
Four CPU tests and both shared suites passed.

Use the [Makefile](Makefile), archived inputs, original data24
and the F146 cache. From this directory with CACHE set, start
with a fresh folder on the RTX 3090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [setup gates](../tasks/00224-forest-paths.json) before
continuing in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
