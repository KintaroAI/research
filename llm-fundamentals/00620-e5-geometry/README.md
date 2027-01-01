# F620 · The summaries stayed distinct while their scores drifted

[Interactive diagnostics](/home/user/data/research/llm-fundamentals/exp_00620/001_geometry/index.html) · [F619 training and retrieval](../00619-e5-routing/README.md) · [Plan](../tasks/00608-e5-geometry.md) · [Saved measurements](/home/user/data/research/llm-fundamentals/exp_00620/001_geometry/summary.json)

**No complete collapse.** Across 500 LongMemEval S histories, both
Transformers retained more effective dimensions than their fixed controls
at all three merges. Every method used fewer directions as it merged
larger groups. The learned Transformers lost them more slowly than
averaging on these inputs.

**The strongest signal was drift.** At the third merge the single-vector
Transformer's scores were 0.911 lower on average than the scores from
averaging. A shift shared across candidates explained 99.93% of the
squared change. The remaining differences still changed the top choice
in 288 of 500 histories. Correcting a shared shift alone would leave
all of those choices unchanged among fully merged candidates.

**Verified 1 January 2027** · Tag `exp/00620`. Plan `4b5a637f`, checks
`95727730`, measurement `7ff1df14`, independent verification and page
`72e63bc2`. Frozen F619 seed 619. All computations ran on CPU.

## What happened to the dimensions?

Participation rank estimates how many equally active directions would
give the observed concentration of variation. The input has 768
coordinates throughout. All rows below use matched sample counts.
The first two merges were trained. The third reused the same weights.

| Method | LongMemEval merge 1 | Merge 2 | Merge 3 | SQuAD merge 1 | Merge 2 | Merge 3 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed means A and D0 | 93.2 | 65.8 | 45.6 | 67.2 | 45.6 | 30.7 |
| B · learned weighting | 93.9 | 66.5 | 46.0 | 67.9 | 46.6 | 31.6 |
| C · one Transformer vector | 109.8 | 85.9 | 62.7 | 94.7 | 85.8 | 70.6 |
| D · two Transformer vectors | 109.8 | 85.1 | 62.5 | 94.6 | 84.3 | 69.9 |

The original vectors had pooled ranks of 126.7 and 91.2 respectively.
The SQuAD values cover three held-out archives. Both Transformer
methods had higher participation and entropy ranks than the matching
control at each merge, in every individual history and article archive,
with both choices of sampled descendants. Both ranks still declined
from merge one through three. The relative loss we planned to look
for did not appear. At merge three C's local participation rank was
a median 1.24 times A's across the 500 histories. The 10th and 90th
percentiles were 1.18 and 1.30.

| LongMemEval at merge 3 | Spread | Entropy rank | Largest direction | Median local participation rank |
|---|---:|---:|---:|---:|
| A and D0 | .102 | 150.4 | 9.37% | 22.6 |
| B | .103 | 151.9 | 9.38% | 22.7 |
| C | .456 | 188.0 | 7.47% | 28.0 |
| D | .500 | 187.1 | 7.39% | 27.8 |

No sampled history had spread below .0889 for any method or depth.
In the two-vector tree, mean cosine between the two slots was .666
for D and .936 for D0 at the third merge. On the article archives
it was .466 versus .929. The two learned slots remain distinguishable.
Diversity alone does not tell us whether they contribute useful,
independent information.

## How far did the vectors move?

Compare C with the vector obtained by averaging the same children
recursively from the original windows. Subtracting each method's own
mean within a history lets us inspect the differences between passages.

| LongMemEval, C against A | Merge 1 | Merge 2 | Merge 3 |
|---|---:|---:|---:|
| Mean cosine for the same positions | .495 | .392 | .108 |
| Mean cosine after centering | .990 | .959 | .913 |
| Centered with positions deliberately mismatched | −.029 | −.036 | −.045 |
| A mean query score | .756 | .782 | .801 |
| C mean query score | .125 | .058 | −.110 |
| Mean change | −.630 | −.724 | −.911 |
| Common share of squared score change | 99.92% | 99.91% | 99.93% |
| Mean correlation of scores within a query | .982 | .928 | .763 |
| Same top group as A | 78.2% | 75.4% | 42.4% |

The original passage score averaged .717. At merge three C still
tracked the differences among passages after centering. The displaced
control lost this correspondence. A vector can preserve relative
directions while moving away from the region that original E5 queries
score highly. This is a descriptive comparison, with no centering
applied in the live search.

| Third merge | Mean change | Common share | Score correlation | Same top group as control |
|---|---:|---:|---:|---:|
| LongMemEval B vs A | −.00012 | 2.52% | .996 | 87.2% |
| LongMemEval C vs A | −.911 | 99.93% | .763 | 42.4% |
| LongMemEval D vs D0 | −.829 | 99.90% | .710 | 49.2% |
| SQuAD B vs A | +.00025 | 4.29% | .994 | 83.6% |
| SQuAD C vs A | −.930 | 99.89% | .569 | 47.0% |
| SQuAD D vs D0 | −.858 | 99.88% | .591 | 53.2% |

The weighted mean B stayed close to A. A small score difference can
still decide which group wins when candidates are close. Agreement
with A or D0 measures a change of choice. Either choice can be wrong.

## Why both problems matter

1. **Different kinds of vectors compete.** We reproduced the 64
   LongMemEval cases where a single original window skipped all
   merges. It beat every merged top vector in C and D each time.
   Its median margin over the strongest merged score was +.705 in C,
   +.626 in D and −.161 in A. Only one of the 64 reached the top 16
   in the original flat ranking. A shared shift can create a large
   bias when a raw vector enters the same competition.
2. **Ordering also changes inside complete groups.** The common
   shift cancels out when all candidates share it. The remaining
   differences matter on the scale of the score spread, which was
   only .0224 in A and .0372 in C at merge three on LongMemEval.
   The held-out article archives have no leftovers. At a capacity
   of 16 windows, C retained the labeled passage on 7,126 questions
   at the second merge versus 6,578 for A. At the third it retained
   4,185 versus 4,415. These are the same F619 decisions, replayed.

The [F619 singleton subset](../00619-e5-routing/README.md#a-leftover-passage-outranked-the-entire-tree)
had identical complete retrieval for A and C on the same 46 of 58
supported questions. Score drift and rank differences do not by
themselves identify the cause of a particular retrieval failure.

### Decision

Keep A as the four-level reference. **Prioritize the fixed first
selection test.** Build the original F618 top means directly from the
original windows, then let the frozen C model choose among their
descendants at the two trained levels. Verify identical top selections
and measure both construction costs. This isolates whether the trained
merges help under a common first choice.

Separately, test whether partial groups during training keep raw and
merged scores comparable. A penalty for low diversity has little
support in these measurements. Reconsider if a matched control shows
a rank or spread deficit. Neither proposed change was tried here.

## Exactly what was measured

Use the [F619 checkpoints and code](../00619-e5-routing/README.md#what-the-merger-learns) unchanged.

| ID | Operation | Compare with |
|---|---|---|
| A | Normalize the sum of adjacent children | Single-vector control |
| B | Learn the relative weight of the children | A |
| C | Add a Transformer correction to the pair mean | A |
| D0 | Keep two fixed means and rank by the better score | Two-vector control |
| D | Correct each mean using both halves of the node | D0 |

F619 trained B, C and D at the first two merges. All three used the same
weights again at depth three. At that depth A, B and C each cover eight
windows per node. Each node in D and D0 covers sixteen windows with two
vectors, one anchored to each half. D attends to both halves when computing
each correction. We measure the vectors individually and use their maximum
for node scores.

### Equal sample counts

Replay the visible prefix in each of 500 LongMemEval S histories with the
frozen E5-base-v2 cache, including the 30 questions without support. Reuse
the three F619 archives of 1,024 windows from 44 held-out SQuAD articles.
There are 2,654 distinct passage rows. The archives reuse some distractors
and assign each of 8,439 questions once.

Rebuild the entire tree in the original similarity order with seed 610.
Omit the final incomplete group of 16 at every depth for the main analysis.
This also omits its first slot when the second slot is partial. That way
the last attention operation in D cannot contaminate the control.
Keep the actual final groups for a separate check of mixed scores.

For each complete group of eight, choose one of its eight original windows
and follow its slot through all three levels. Use the same positions for
every method. Shift by four within the group for a second draw. Both have
the same final ancestors. The shifted draw tests sensitivity to which
descendants we sample. It supplies no independent replication at the top.
We sampled 62,492 paths per depth in LongMemEval and 384 per depth in SQuAD.

### Spread and effective dimension

Center each vector by subtracting its own history's mean at that depth.
Let the resulting rows be X. Pool the within-history scatter matrices
`XᵀX` over a panel and divide by the total number of sampled paths.

* **Spread** is the trace, or mean squared distance from the center. It
  reaches zero for identical vectors. We flagged values up to 1e-10 for
  numerical collapse, based on the squared F619 unit-norm tolerance.
* Let p be the positive eigenvalues divided by their sum. **Participation
  rank** is `1 / sum(p²)`. **Entropy rank** is `exp(−sum(p log p))`.
  Equally shared variation in ten directions gives ten in both measures.
  The first is more sensitive to large components. These are estimates
  of effective dimension, distinct from the fixed 768 coordinates.
* The pooled ranks can reach at most 768 for LongMemEval and 381 for
  SQuAD after centering the three archives. Local ranks have a much lower
  ceiling of one fewer than the sampled paths within a history. Compare
  methods at the same depth and on the same panel.

For matching cosine, use the corresponding fixed vector in the same
position. For centered cosine, center each method separately, then
normalize each row. Shift the control halfway around the sampled sequence
to break the correspondence while keeping its distribution. The slot
comparison uses every complete D or D0 node and both original unit vectors.

### Separating score changes

For each query, score every complete node at one level. Let d be the
learned score minus the matched control score at each node and b the
mean of d across nodes. The exact identity is

```text
sum(d²) = number_of_nodes × b² + sum((d − b)²)
```

The common share divides the sum of the first terms by total squared
change across queries. It measures how much scores moved together.
Within a query a common shift preserves all rankings among those nodes.
It can still make an unchanged passage win against them. The remaining
differences can change ordering even if their squared magnitude is small.
A lower common share on a tiny overall change can be benign.

Report mean offsets and mean Pearson correlations across queries. For
winner agreement compare the first maximum in similarity order. For
exact replay of F619 target survival use the original earliest-window
tie rule. The independent depth tests have room for 16 passages per
level. These diagnostic scans do not model live lookup costs or change
F619 retrieval. No new reader scores were produced.

## Verification and reproduction

The [plan](../tasks/00608-e5-geometry.md) and [thresholds](../tasks/00608-e5-geometry.json)
preceded measurement. All 21 setup gates passed. We checked the
F615 cache, F619 frozen weights and original results, held-out vectors,
history lengths and singleton coverage. Constant vectors, one-dimensional
and isotropic fixtures, rotation, a common score shift and a separate SVD
checked the readout. The pilot required both extremes of the original
singleton rankings and the first 128 held-out questions to reproduce for
each arm. The full check required every held-out depth mask and all 64
singleton cases. No checkpoint or grouping changed. The closed exam
stayed sealed.

[Makefile](Makefile) · [Measurement](../dev/e5_memory/geometry.py) · [Tests](../dev/e5_memory/test_geometry.py) · [Independent calculations](../dev/e5_memory/verify_geometry.py) · [Offline plots](page.py)

From the repository root, use the [open suite setup](../../MEMORY_EVAL.md)
with the pinned F615 vectors, F619 archives and checkpoints. Choose a fresh
destination. The default paths are under `~/data/research`.

```bash
base="$HOME/data/research/llm-fundamentals"
make -C llm-fundamentals/00620-e5-geometry all \
    OUT="$base/exp_00620/reproduction"
```

The first run used a hash-checked local copy of F615 at
`SHORT=/tmp/quadlab/short`. The [artifact directory](/home/user/data/research/llm-fundamentals/exp_00620/001_geometry/)
contains the gate evidence, per-history measurements, both draws of
the pooled scatter matrices, summary, verification and comparison page.
The lab ledger is `./lab status geometry620`.

The checker validated 8,048 history and method records, 64 pooled
matrices, 126,585 held-out target decisions and 960 singleton margins.
It rebuilt all three article archives and three conversation histories
covering a complete final group and both singleton layouts. Direct
singular values on these six cases agreed with the 192 sampled spectra
to within 4e-13 on both effective ranks. For the remaining histories it
used saved per-history statistics and pooled matrices. The replay shares
the F444 ordering and trained forward passes with the measurement.

A separate end-to-end Makefile run using the archived cache reproduced
all seven files byte for byte. The 28 suite tests, six pinned source
checks, 3,434 public cases with gold and damaged controls, five geometry
tests and the topic tests passed. The offline comparison passed all six
method and panel combinations at five widths from 320 to 1,200 pixels.

These panels reuse the F619 checkpoints, archives and questions. The
two draws share ancestors. Repeated conversations and distractors
limit independence. Distinct vectors could encode incidental variation.
These results establish neither semantic understanding nor the effect
of changing the loss.
