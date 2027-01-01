# F619 · Can a learned summary keep the right branch open?

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/index.html) · [Training and depth](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/training.html) · [Plan](../tasks/00607-e5-routing.md) · [F618 reference](../00618-e5-octets/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/)

**Keep averaging as the four-level reference.** It recovered all required
sessions on 388 of 470 LongMemEval S questions. Learned weighting reached
384, a small Transformer 379 and two learned vectors 363. The two-vector
control got 361. All met the comparison budget. None reached 390.

**The Transformer learned a useful ranking at the depths it saw.**
On held-out articles, its second merge kept the answer passage on 548
more of 8,439 questions than averaging, given room for 16 windows.
Reusing the same weights at a third merge lost 230 relative to averaging.
In all 64 real histories with one leftover window, its unchanged vector
beat every merged top vector in both Transformer methods. We need to test depth
and score compatibility separately.

**Verified 1 January 2027** · Tag `exp/00619`. Plan `88779382`,
thresholds `17788429`, models `a3237507`, training and replay `b7096f5a`.
One seed. These are evidence retrieval tests. Only the synthetic copy
panel used a reader. No generative model answered questions.

## LongMemEval S

We return up to four sessions. Complete retrieval requires every
supporting session. The denominator includes 14 questions requiring
more than four. All five approaches returned four records on all 30
requests without support. Every request counts toward cost.

| Method | Complete /470 | One source /170 | Several /300 | Any /470 | Comparisons |
|---|---:|---:|---:|---:|---:|
| A · normalized mean | **388** | 159 | 229 | 454 | 119,168 |
| B · learned weights | 384 | 159 | 225 | 454 | 119,172 |
| C · Transformer | 379 | 158 | 221 | 453 | 118,699 |
| D0 · two fixed vectors | 361 | 159 | 202 | 455 | 119,062 |
| D · two learned vectors | 363 | 157 | 206 | 450 | 118,126 |

The [F612 original scan](../00612-e5-retrieval/README.md) found 392
with 133,692 comparisons. The [F615 short-window scan](../00615-e5-short/README.md)
found 407 with 503,731. [F617 three levels](../00617-e5-parents/README.md)
found 391 with 150,117. These are archived results. Our target required
390 or more, a gain against the fixed control, fewer than 133,692 vector
comparisons, and improvement on the held-out article search.

### Did the same questions succeed?

| Comparison | Kept | Gained | Lost | Net and 95% interval | Paired p | Changed order or members /500 | Different set /500 |
|---|---:|---:|---:|---|---:|---:|---:|
| B vs A | 380 | 4 | 8 | −4 [−11, +3] | .388 | 199 | 165 |
| C vs A | 374 | 5 | 14 | −9 [−18, −1] | .064 | 291 | 260 |
| D vs D0 | 339 | 24 | 22 | +2 [−11, +15] | .883 | 306 | 279 |
| D vs A | 351 | 12 | 37 | −25 [−39, −12] | <.001 | 445 | 415 |

Each interval comes from 20,000 paired question resamples with seed
617. The two-sided exact sign test considers just the questions with
different outcomes. These summaries can disagree near a threshold,
especially with few changes. They omit seed variation, dependence
among questions and adjustment for multiple comparisons. D gained
two over its own control. D0 recovered 27 fewer than A. Group size,
maximum scoring, the number of nodes opened and precision all changed.

### When did a passage disappear?

| Method | Every needed session after top, middle, last selection | Every session's strongest passage after the same selections | Final four |
|---|---|---|---:|
| A | 470 → 460 → 414 | 392 → 325 → 267 | 388 |
| B | 470 → 457 → 411 | 390 → 319 → 264 | 384 |
| C | 470 → 461 → 403 | 363 → 327 → 263 | 379 |
| D0 | 469 → 449 → 389 | 377 → 273 → 215 | 361 |
| D | 469 → 449 → 388 | 345 → 273 → 204 | 363 |

The strongest passage here maximizes the original query score over
**all** windows in the session. A weaker passage can still retrieve
the right session. For the 14 losses of C against A, every required
session still had some passage after the first two selections. Eleven
lost a session at the last selection and three during final ranking.
For the same 14, all of A's best **visited** passages survived in
only six cases after the first selection, four after the second and
none after the third. A tied winner counts. The last measure uses A
as its reference throughout the replay.

Against A, B first lost one success at the middle selection, five
at the last and two during ranking. D lost one, fourteen and seven
respectively against D0. Neither lost a whole session from a previous
success at the first selection.

### A leftover passage outranked the entire tree

This [post hoc audit](boundaries.py) explains the lower comparison counts.
The three learners trained on complete archives of 1,024 passages. In
a real archive a lone child passes through unchanged. The leftover
depends on similarity order and can come from any time.

On 64 of the 500 histories, window count modulo eight was one. The
unmerged window had a median rank of **723** among a median of 1,017
originals. Only one made the top 16. Only one belonged to a required
session. Its median cosine with the query was **0.701**.

| Method | Median best merged score at merge 1 | Merge 2 | Merge 3 | Lone window beat all top vectors | Reached final candidates |
|---|---:|---:|---:|---:|---:|
| A | .852 | .858 | .861 | 0/64 | 0/64 |
| B | .852 | .859 | .861 | 0/64 | 0/64 |
| C | .276 | .212 | −.005 | **64/64** | **64/64** |
| D0 | .852 | .858 | .861 | 0/64 | 0/64 |
| D | .323 | .183 | .077 | **64/64** | **64/64** |

We ranked each original and scanned each full level separately. The
table excludes the lone vector from each maximum. In D and D0 it can
share a top node with a second vector. In D the raw vector also
contributed to the other slot through attention in 33 of 64 cases. In 31
it stood alone. We compared individual scores before grouping and
used the actual window counts to check survival.
At the bottom a final group of one leaves 15 windows in C and 13 in D.

The loss compares groups **within** a depth. Adding the same constant
to every group score for one question leaves its softmax unchanged.
This permits a large shift in absolute score while relative ranking
improves. A raw embedding that skips merges then competes on a
different scale. This is one possible explanation for the behavior.

When one to four windows remained, opening that group in A, B or C
exposed only 63 middle vectors. C opened it 249/250 times, A 14 and B
11. C won one and lost ten against A on the 232 supported questions
there, for 181 vs 190. Both scored 198 on the other 238, trading four
each way. **The 58 supported singleton cases had the same 46 successes
for A and C.** The extra attention to leftovers alone cannot explain
the losses. The reversal at depth three also occurred on full archives.

### Work and wall time

| Method | Cached lookup p50 / p95 ms | Mean build ms | Mean returned bytes | Requests returning fewer than four |
|---|---:|---:|---:|---:|
| A | .460 / .504 | 49.81 | 51,033 | 19 |
| B | .518 / .562 | 49.19 | 51,261 | 20 |
| C | .510 / .545 | 63.65 | 51,357 | 10 |
| D0 | .581 / .627 | 48.26 | 51,876 | 13 |
| D | .594 / .638 | 64.86 | 52,690 | 7 |

All scanned 63,185 top vectors and had a total ceiling of 119,185
comparisons. The differences in work came from partly filled groups.
D's left and right scores won 15,528 and 15,947 times across all
fully populated top nodes. Another 235 had only one slot. Both slots
could win, which says little about how much information each adds.

Timings cover one CPU run in fixed order with E5 vectors cached. Build
includes materializing the visible history, ordering and constructing
the tree. Retrieval excludes embedding cost and diagnostic scans.
The top scan is still linear in archive size at fixed depth. Fewer
dot products gave no median latency improvement over A.

### Other open tasks

| Test | Eligible | A | B | C | D0 | D |
|---|---:|---:|---:|---:|---:|---:|
| MuSiQue | 2,417 | 623 | 625 | 634 | 602 | 611 |
| LoCoMo-Plus | 401 | 1 | 1 | 1 | 1 | 2 |
| NoLiMa original hosts, 16 / 256 | 58 each | 42 / 15 | 42 / 13 | 42 / 18 | 44 / 15 | 44 / 13 |
| NoLiMa fixed prefix, 16 / 256 | 58 each | 18 / 3 | 18 / 3 | 18 / 6 | 17 / 3 | 17 / 5 |
| MQAR exact copy with evidence, 4,096 | 8 | 7 | 7 | 5 | 7 | 6 |
| Bridges, 4,096 | 2 | 1 | 1 | 0 | 1 | 0 |
| Revisions, 4,096 | 4 | 4 | 4 | 3 | 4 | 1 |
| Chains, 4,096 | 3 | 1 | 1 | 1 | 1 | 1 |
| Constraints, 4,096 | 2 | 1 | 1 | 2 | 1 | 2 |

All rows require complete evidence. Rotating the 58 fixed questions
gave one hit per method at size 16 except D with two, and zero at
256. Use fixed prefixes to compare lengths. The smaller panels show
mixed changes, including a gain for C on MuSiQue and a loss on the
copy test. The interactive table covers all 25 panels, including
the short synthetic cases and both NoLiMa variants.

## Did the same rule work one level deeper?

This is a separate task on 8,439 questions about 44 held-out articles
from the [SQuAD v1.1 training file](https://rajpurkar.github.io/SQuAD-explorer/).
Each question has one designated answer window in a 1,024-window
archive. We test whether the search can find that window. This does
not score answers or give an official SQuAD result.

To isolate depth, rank all groups at one level without pruning earlier
levels. Keep a **constant capacity of 16 original windows**. That is
eight groups of two at the first merge, four of four at the second and
two of eight at the third for A, B and C. Two-vector methods keep half
as many groups, each twice as large. These full-level scans are separate
diagnostics outside live lookup work.

| Method | Merge 1, trained depth | Merge 2, trained depth | Merge 3, new depth |
|---|---:|---:|---:|
| A · mean | 8,034 | 6,578 | 4,415 |
| B · weighted | 7,981 (−53) | 6,609 (+31) | 4,583 (+168) |
| C · Transformer | 8,198 (+164) | 7,126 (+548) | 4,185 (−230) |
| D0 · fixed pair | 7,670 | 5,547 | 3,324 |
| D · two vectors | 7,915 (+245) | 6,120 (+573) | 3,064 (−260) |

Differences compare B and C with A, D with D0. At the second merge C
gained 6.49 percentage points over A, with a 95% interval of +5.65 to
+7.34. At the third it lost 2.73 points, interval −4.07 to −1.29.
D also reversed, from +6.79 to −3.08 points. B gained 1.99 points
at the third merge, interval +1.06 to +2.91. Choosing the best window
from a full E5 scan as the target gives the same direction at depth
three. B gained 210, C lost 311 and D lost 308 against their controls.

The final search uses a more generous top selection. Each lookup scores
128 summary vectors at the top, 64 at the middle, 32 at the bottom and
16 windows. All counts below require the target to survive every earlier
selection. The flat scan found the designated window in 8,154 of its
top-four lists with 1,024 comparisons each.

| Method | 256 windows left | 64 left | 16 left | Final four | Changes | Paired 95% interval in points |
|---|---:|---:|---:|---:|---|---|
| A | 8,167 | 7,909 | 7,770 | 7,703 | reference | — |
| B | 8,189 | 7,911 | 7,736 | 7,669 | +115 / −149 | −0.90 to +0.03 |
| C | 8,010 | 7,948 | 7,851 | 7,743 | +324 / −284 | −0.55 to +1.34 |
| D0 | 8,000 | 7,515 | 7,253 | 7,230 | reference | — |
| D | 7,716 | 7,566 | 7,366 | 7,337 | +515 / −408 | −0.05 to +2.45 |

**The first selection accounted for 260 of C's 284 losses and 348
of D's 408.** Conversely, the trained lower levels let them make up
ground among queries that passed through. B lost 68 of its 149 at
the last summary selection alone. The flat top-scoring window reached
the end on 7,996 / 7,996 / 7,959 / 7,542 / 7,565 questions in table
order. Matching the annotation and preserving the strongest flat
match are different outcomes.

We bootstrapped paired outcomes by held-out article, 20,000 resamples
with seed 619. Shared distractors can couple articles. None of the
final four differences against its matched control excludes zero.
The depth diagnosis describes where each route lost evidence.
Separating depth from changes in the number and content of competing
groups would require another controlled test.

## What the merger learns

All methods start with the same frozen 768-dimensional E5-base-v2
vectors and the same F444 similarity order at the visible cutoff.
Windows have at most 120 content WordPieces and overlap by eight
inside one record. Construction never sees the incoming query.
We keep every original for final scoring. Ties use the earliest
original window. A request returns up to four distinct records in
order of their best visited window.

| Arm | Recursive operation | Windows per node, bottom to top | Nodes opened, top to bottom |
|---|---|---|---|
| A | F618 normalized mean | 2, 4, 8 | 32, 16, 8 |
| B | Sigmoid gate on the difference between two children | 2, 4, 8 | 32, 16, 8 |
| C | Transformer correction to the mean | 2, 4, 8 | 32, 16, 8 |
| D0 | Two normalized means, one per half | 4, 8, 16 | 16, 8, 4 |
| D | Two corrected means, attention across both halves | 4, 8, 16 | 16, 8, 4 |

B learns one linear score on the scaled difference, with complementary
weights on the two children. C and D project to width 96, use one
pre-normalized block with four attention heads, GELU and a 192-wide
feedforward layer, then pool the transformed inputs within each pair.
Each correction is projected to 768 dimensions and added to the
pair's unit mean. All outputs are normalized. B starts at equal
weights. Both Transformers start with a zero output projection.
A alone retains float64 pair summaries and float64 accumulation
from F618. Learned merges and D0 use float32. Retrieval uses float64 scores. Training uses float32.

D and D0 start by treating two leaves per half as inputs. At subsequent
merges the two slots from each child act as that half's inputs. Use the
better of the two scores to rank a node. A lone vector passes through.
Absent slots cost nothing. Each method scores at most
`ceil(n/8) + 64 + 32 + 16` vectors on a history of `n` short windows.
Grouping and the number of independent decisions differ between A
and D0. Only D versus D0 isolates the learned two-slot correction.
A two-slot tree with twice the search budget remains untested here.

### Training data and objective

We used [the original training JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json)
with the hash in the plan. Shuffle the 442 articles once with seed 619.
Keep one window containing each first annotated answer, breaking ties
by balanced margin then earlier position. Share identical passage rows.
Exclude exact question and window token matches with the open cache
and across splits. This cannot exclude semantic overlap or prior E5
exposure. The held-out passages are answer-bearing windows, which
differs from the distribution of arbitrary session text.

| Split | Articles | Windows | Questions | E5 top one /256 | Rotated /256 |
|---|---:|---:|---:|---:|---:|
| Train | 354 | 22,530 | 69,175 | 248 | 0 |
| Development | 44 | 2,904 | 9,419 | 230 | 1 |
| Test | 44 | 2,654 | 8,439 | 244 | 0 |

Out of 87,599 original questions we kept 87,033. We skipped 274
with no containing window, 289 repeated or colliding questions and
three exact matches from the training split encountered in the test split.
The setup check uses one cue for each of 256 distinct windows per split.
A separate audit reconstructed the token boundaries and exclusions.

Shuffle training windows into 1,024-window archives eight times, with
23 archives per reshuffle. The `archives` field of `training.json` counts
reshuffles. Complete a short last archive with distractors from the
beginning. For development and test use a single permutation per split
with seeds 620 and 621. Each question is counted once per evaluation.
In each archive, sort by F444 without using the question. No example
crosses archives within an update.

Sample one archive proportional to its assigned question count and
draw 128 of its questions with replacement per step. All three learners
see exactly the same 4,096 draws of these batches. At each of two
merges, take a softmax of the query scores across groups. Average the
cross entropy against the annotated group and against the distribution
obtained from each group's highest frozen leaf score. Use temperature
0.015 for the student and the flat targets. Average both depths equally
and backpropagate through both applications of the shared parameters.
E5, original leaves, similarity ordering and final scorer are frozen.

### Fit and selection

AdamW with weight decay .01, 128-step warmup to 0.0003, cosine decay
to a tenth and gradient norm clipping at one. Seed 619, one RTX 3090.
Pick minimum mean development loss at steps 16, 64, 128 and every
256 steps through 4,096. Neither the third merge nor any public score
influences selection. GPU peak below is PyTorch allocated memory
during fitting, excluding the separate E5 preparation.

| Model | Parameters | Initial loss | Selected loss | Step | Fit s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| B | 768 | 2.1364 | 2.0921 | 3,584 | 18.9 | 357.4 |
| C | 223,296 | 2.1364 | 1.8787 | 4,096 | 53.7 | 387.2 |
| D | 223,296 | 1.9468 | 1.7348 | 4,096 | 52.9 | 371.8 |

D has fewer groups, so compare losses within each model. At merge
two C improved annotated cross entropy from 2.272 to 1.769 while
flat-target loss rose from 2.581 to 2.618. D moved from 2.075 to
1.668 on annotations and from 2.332 to 2.385 on flat scores. B
improved both losses. A lower combined loss did not guarantee closer
agreement with the frozen scan.

## Decision and next test

Keep A as the four-level reference. Requiring all supporting sessions
exposed failures that a single hit would hide. Two vectors per group
cost independent search decisions at fixed work. Neither Transformer
demonstrated reliable transfer of its ranking beyond the trained depths.

**Proposal.** Keep the first selection identical to F618 with its
original tree of means. At the two lower selections substitute C's
frozen summaries. Compute the top vectors independently from the
original windows so they stay identical to A. Verify all first
selections, charge both builds and compare against A and C on the
same histories and held-out articles. This isolates the contribution
of the learned lower levels under a common first selection.

Investigate score compatibility separately by including incomplete
archives during training. Measure whether an unchanged vector can
still dominate learned summaries and whether any fix helps actual
retrieval. Keep the width-44 proposal separate. None of these changes
was tested here.

## Verification

The [lab plan](../tasks/00607-e5-routing.md) and
[thresholds](../tasks/00607-e5-routing.json) preceded scoring. All 23
gates passed. The 28 suite tests and six pinned input files covered
3,434 public histories with intact and damaged evidence. Additional
tests checked gradients through both merges, the two training targets,
unchanged input vectors, isolation of neighboring nodes, 27 tail and
tie sizes per arm and nonzero corrections. A planted target disappeared
when the top summaries were rotated and returned on full opening.
The original F618 arm matched all 3,637 cached rankings and costs.

[Held-out replay](../dev/e5_memory/verify_transfer.py) reconstructed
three archives and checked each of 8,439 questions separately, including
the 16-window diagnostics and paired counts. [Suite replay](../dev/e5_memory/verify_route.py)
checked all 18,185 rankings, costs, scores and labels at the actual
visible prefixes. Both share the underlying vectors, F444 ordering
and frozen learned forward passes. The suite replay reconstructs A
and sorts entire levels to check which descendants were eligible.
These extra dot products and the diagnostic full scans are outside
query time. A separate audit rechecked exact exclusions, the sampling
stream, checkpoint selection and the main paired counts from raw logs.
The topic tests passed before and after the comparison. The documented
five-system example ran from the archived checkpoints. Both interactive
pages passed browser checks at 375 and 1,180 pixels wide. The closed
exam stayed sealed.

## Reproduce

[Makefile](Makefile) · [Training data](../dev/e5_memory/route_data.py) · [Gates](../dev/e5_memory/route_check.py) · [Admission check](../dev/e5_memory/route_gate.py) · [Tests](../dev/e5_memory/test_routing.py) · [Training](../dev/e5_memory/route_learn.py) · [Merger and search](../dev/e5_memory/routing.py) · [A](../dev/e5_memory/octets.py) · [B](../dev/e5_memory/route_b.py) · [C](../dev/e5_memory/route_c.py) · [D0](../dev/e5_memory/route_d0.py) · [D](../dev/e5_memory/route_d.py) · [Held-out test](../dev/e5_memory/route_transfer.py) · [Depth analysis](depth.py) · [Suite analysis](analysis.py) · [Boundary audit](boundaries.py) · [Comparison](page.py) · [Learning curves](training_page.py)

Use the [open suite setup](../../MEMORY_EVAL.md#compare-retrieval-trained-summaries)
and F612, F615 and F618 inputs. E5-base-v2 revision
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, PyTorch 2.10.0+cu128,
Transformers 5.2.0, NumPy 2.4.2. The experiment ran the targets in
stages. From the root, with a new destination and local cache copies, run

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00612/frozen_e5" "$work/model"
cp -r "$base/exp_00615/vectors" "$work/short"
curl -fSL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json \
  -o "$work/train-v1.1.json"
TMPDIR=/dev/shm make -C llm-fundamentals/00619-e5-routing all \
  MODEL="$work/model" SHORT="$work/short" SQUAD="$work/train-v1.1.json" \
  WORK="$work/training" OUT="$base/exp_00619/reproduction"
```

The archive under `exp_00619` contains the raw training source, prepared
`training/` matrices and provenance, and `001_routing/` checkpoints,
curves, gates, transfer masks, per-panel logs, replay and summaries.
The ledger is `./lab status summary619`. Check `training.json` for hashes,
`transfer.json` and `depth.json` for SQuAD, and `summary.json` and `boundaries.json` for the
open panels. The fixed checkpoints suffice for the open retrieval tests.
