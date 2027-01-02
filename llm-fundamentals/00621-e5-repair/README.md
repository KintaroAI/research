# F621 · Can a learned summary work beyond its training depth?

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/index.html) · [Plan](../tasks/00609-e5-repair.md) · [F619 models](../00619-e5-routing/README.md) · [F620 diagnosis](../00620-e5-geometry/README.md) · [Data and traces](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/)

**Keep averaging for conversation memory.** It retrieved every required
session on 388 of 470 supported LongMemEval S questions. The best of
three changes, a hybrid using averaging for the first decision, reached
383. All three stayed within budget and improved held-out article
retrieval. None reached the planned 390 conversation successes.

**Mixed-depth training corrected much of a specific scoring error.**
In 64 histories a single original passage remained unmerged. The
previous Transformer put it first in all 64. Mixed training put it
first twice. All five methods still got 46 of the 58 supported
questions in those histories right. A calibrated score at the top
does not guarantee that the right passages make the final four.

**Verified 1 January 2027** · Tag `exp/00621`. One seed. These are
retrieval results. Only a synthetic copy check used a reader. The
closed exam remained sealed.

## What changed?

We used the same [F615](../00615-e5-short/README.md) embeddings,
visible history and similarity order throughout. A leaf holds one
frozen E5-base-v2 vector for up to 120 content WordPieces. Adjacent
windows overlap by eight within a record. The tree combines neighbors
in similarity order into pairs, quartets and groups of eight. The
third merge makes the first search decision.

| Method | How a summary is formed |
|---|---|
| A · mean | [F618](../00618-e5-octets/README.md) recursively normalizes the sum of two children. A single child passes through unchanged in every method. |
| C · Transformer | F619 learns a correction to the normalized sum. It shares weights over three merges and trained on the first two. |
| H · hybrid | Use A's top level computed from the original leaves. Separately compute C's first two levels from the leaves. Charge both builds. No fitting. |
| L · alignment | Fit a fresh C with an extra penalty for shifts in the mean and coordinate standard deviations relative to original passages. |
| M · mixed depth | Fit a fresh C with half the loss on the original task and half on contests among original windows, pairs and quartets. |

The question arrives after construction. Score **all** groups of
eight, open the best 32, keep 16 groups of four, then eight pairs.
Rank at most 16 original windows and return up to four distinct
records by best visited score. A tie favors earlier original positions.
Each comparison uses one 768-dimensional vector. The search scans
about one eighth of the archive at fixed depth, so its cost still
grows linearly per query.

## Conversation memory

LongMemEval S requires all supporting sessions in the four returned
records. Fourteen of the 470 supported questions need more than four.
The 30 unsupported requests count toward cost and never produced
an empty result. No method learned to abstain.

| Method | All /470 | Single /170 | Multiple /300 | Any /470 | Scores on 500 |
|---|---:|---:|---:|---:|---:|
| A | **388** | 159 | 229 | 454 | 119,168 |
| C | 379 | 158 | 221 | 453 | 118,699 |
| H | 383 | 158 | 225 | 454 | 119,141 |
| L | 377 | 156 | 221 | 451 | 118,777 |
| M | 380 | 157 | 223 | 453 | 119,048 |

The target required at least 390 complete successes, fewer than
133,692 comparisons and a positive held-out article gain over A.
The archived [original scan](../00612-e5-retrieval/README.md) got
392 at that cost. Scanning all short windows in F615 got 407 with
503,731 comparisons.

| Method | Gained / lost vs A | Net vs A [95%] | Gained / lost vs C | Net vs C [95%] |
|---|---:|---:|---:|---:|
| H | 5 / 10 | −5 [−13, +2] | 7 / 3 | +4 [−2, +10] |
| L | 6 / 17 | −11 [−21, −2] | 10 / 12 | −2 [−11, +7] |
| M | 7 / 15 | −8 [−17, +1] | 11 / 10 | +1 [−8, +10] |

Intervals resample 470 paired outcomes 20,000 times with seed 617.
All changes versus C are inconclusive here. Against A, L was worse
on this panel. The intervals omit seed variation, repeated use of
these questions and multiple comparisons.

### Where did the evidence disappear?

| Method | All sessions after top → middle → pair selection | Strongest original passage of each required session, same stages | Final four |
|---|---|---|---:|
| A | 470 → 460 → 414 | 392 → 325 → 267 | 388 |
| C | 470 → 461 → 403 | 363 → 327 → 263 | 379 |
| H | 470 → 461 → 412 | 392 → 342 → 271 | 383 |
| L | 470 → 455 → 404 | 392 → 310 → 253 | 377 |
| M | 468 → 459 → 412 | 385 → 317 → 267 | 380 |

The strongest original passage comes from scoring the entire
history. A weaker passage from the same session can also succeed.
For questions A got right and a variant missed, we separately traced
the best passage **A actually visited** in each required session.

| Method | A successes lost | Multi-session losses | First loss of a session at top / middle / pair / final rank | All of A's best visited passages survive top → middle → pairs |
|---|---:|---:|---|---|
| C | 14 | 13 | 0 / 0 / 11 / 3 | 6 → 4 → 0 |
| H | 10 | 9 | 0 / 0 / 4 / 6 | 10 → 8 → 1 |
| L | 17 | 14 | 0 / 2 / 9 / 6 | 14 → 8 → 1 |
| M | 15 | 13 | 0 / 0 / 9 / 6 | 10 → 6 → 1 |

H preserved every required session through the middle selection on all
ten losses. **Seven lost at least one of A's best remaining passages
when the search chose pairs.** Even among the six apparent final
ranking losses, five had already lost a best passage. None of these
ten histories had a lone window at the top. This analysis identifies
a place to intervene. It cannot establish that substituting a
different pair score would restore the answers or preserve H's five
new successes.

### Incomplete groups

We inspected the 64 histories with one window left over after forming
groups of eight. The unpaired window passes through unchanged. Only
one belonged to a required session. A different one was among the
16 strongest original windows. Session labels cannot establish
whether a particular window contains useful text.

| Method | Lone window beats every other vector at merge 1 → 2 → 3 | Median top margin | Opened at top → middle → visited | From required session visited /1 |
|---|---|---:|---|---:|
| A | 0 → 0 → 0 | −.161 | 0 → 0 → 0 | 0 |
| C | 64 → 64 → 64 | +.705 | 64 → 64 → 64 | 1 |
| H | 64 → 64 → 0 | −.161 | 0 → 0 → 0 | 0 |
| L | 6 → 22 → 49 | +.024 | 64 → 60 → 23 | 1 |
| M | 0 → 0 → 2 | −.085 | 28 → 5 → 2 | 0 |

The first numeric column scans each level in isolation. H discarded the lone
window before the two learned levels could use it. Both M winners
came from sessions outside the evidence labels. One had a top-16
original score. M opened the one from a required session at the
first two selections and then pruned it.
All five methods returned the required session in this case,
including the three that pruned the lone window.
The [page](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/index.html)
breaks down retrieval for all eight possible remainders.

### Did the score distributions move closer?

| Method | Mean score at merge 3 | Offset vs A | Score correlation with A | Same winner as A | Centered effective rank |
|---|---:|---:|---:|---:|---:|
| A | .801 | 0 | 1 | 100% | 45.6 |
| C | −.110 | −.911 | .763 | 42.4% | 62.7 |
| H | .801 | 0 | 1 | 100% | 45.6 |
| L | .563 | −.238 | .918 | 60.8% | 65.9 |
| M | .683 | −.118 | .944 | 64.4% | 59.1 |

As in F620 we compare complete groups, center within history and
use matched paths from 62,492 complete octets over 500 histories
for participation rank. Score statistics average over histories.
All three changes reduced the absolute mean offset and the number
of unrelated singleton wins versus C. H does this by construction
at the top. Its lower scores are unchanged. M had the smallest
offset among the fully learned models. The higher ranks alone
do not predict retrieval quality.

## Held-out articles

Each SQuAD question has one designated answer window. The final
column below counts that window anywhere in the four returned.
Each actual search scores 128 + 64 + 32 + 16 = 240 vectors in a
1,024-window archive. Independent checks of one whole level allow
exactly 16 underlying windows at every depth. They measure ranking
at that depth and are excluded from the search budget.

| Method | Direct at merges 1 → 2 → 3, room for 16 | Actual survival after top → middle → pairs | Final four /8,439 |
|---|---|---|---:|
| A | 8,034 → 6,578 → 4,415 | 8,167 → 7,909 → 7,770 | 7,703 |
| C | 8,198 → 7,126 → 4,185 | 8,010 → 7,948 → 7,851 | 7,743 |
| H | 8,198 → 7,126 → 4,415 | 8,167 → 8,086 → 7,986 | 7,888 |
| L | 8,172 → 7,047 → 4,973 | 8,264 → 8,120 → 8,002 | **7,905** |
| M | 8,192 → 6,964 → 4,779 | 8,209 → 8,057 → 7,953 | 7,848 |

The full E5 scan got 8,154. At the unseen third merge L recovered
788 more answer windows than C in the direct test and M recovered
594 more. Both improved over A there. H used A's decisions exactly,
then improved over A by 185 final answers without a new fit.

| Method | Gains / losses vs A | Change vs A, percentage points [95%] | Gains / losses vs C | Change vs C, percentage points [95%] |
|---|---:|---:|---:|---:|
| H | 217 / 32 | +2.19 [+1.69, +2.68] | 281 / 136 | +1.72 [+1.05, +2.49] |
| L | 316 / 114 | +2.39 [+1.69, +3.10] | 279 / 117 | +1.92 [+1.35, +2.54] |
| M | 267 / 122 | +1.72 [+0.99, +2.48] | 288 / 183 | +1.24 [+0.52, +2.03] |

We resampled 44 held-out articles with all their questions 20,000
times, seed 619. All six intervals exclude zero. The 17-question
gap between L and H is small and does not establish superiority.
The same three archives and shared distractors limit independence.
We reused F619's test articles for diagnosis. This is evidence for
retrieval on held-out articles in the training domain. In conversation
memory, one record can contain many competing windows and one
question often needs several records. Which difference matters
most remains open.

## Costs and other tasks

| Method | Cached lookup p50 / p95 ms | Summary computation ms | Total build ms | Mean bytes returned | Fewer than four /500 |
|---|---:|---:|---:|---:|---:|
| A | .311 / .500 | 1.74 | 41.77 | 51,033 | 19 |
| C | .302 / .531 | 15.10 | 55.12 | 51,357 | 10 |
| H | .291 / .501 | 14.43 | 54.46 | 51,389 | 12 |
| L | .318 / .541 | 14.95 | 54.97 | 51,038 | 12 |
| M | .321 / .564 | 14.95 | 54.97 | 51,544 | 13 |

One CPU replay with alternating method order and embeddings cached.
Each method pays the common mean 1.22 ms to prepare the visible
history and 38.81 ms to order it. H includes the full A construction
and C's two lower levels. Timing excludes embedding, scoring the
answers, complete-level diagnostics and disk logging. These small
lookup differences cannot establish a speed advantage.

| Other open checks | Eligible | A | C | H | L | M |
|---|---:|---:|---:|---:|---:|---:|
| MuSiQue | 2,417 | 623 | 634 | 634 | 630 | 629 |
| LoCoMo+ | 401 | 1 | 1 | 1 | 1 | 1 |
| NoLiMa fixed prefix, 16 records | 58 | 18 | 18 | 18 | 18 | 18 |
| NoLiMa fixed prefix, 256 records | 58 | 3 | 6 | 6 | 6 | 4 |
| Rotated questions, both fixed sizes | 116 | 1 | 1 | 1 | 1 | 1 |
| Synthetic copy, exact with all evidence | 24 | 21 | 19 | 21 | 20 | 20 |

See the [dashboard](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/index.html)
for the full 25 groups, including local and original NoLiMa tasks.
The fixed prefix controls a known lexical shortcut. LoCoMo+ remains
near the floor. The suite tests evidence addresses, with no
generative answer or reasoning claim.

## Training and verification

We reused the [F619 split and training stream](../00619-e5-routing/README.md).
The train, development and test sets contain 354 / 44 / 44 articles
and 69,175 / 9,419 / 8,439 questions. No shared article crosses
splits. This cannot exclude semantic overlap or E5 pretraining
exposure. SQuAD labels alone informed fitting. Each update draws
128 questions from one 1,024-window archive. The same 4,096 draws,
seed 619, frozen vectors, order seed 610 and network constructor
apply to C, L and M. Each learned merger has 223,296 parameters,
one width-96 block with four heads and a 192-wide feedforward layer.
The final correction starts at zero.

* **Shared loss.** At each of two merges average the cross entropy
  for the annotated group and the cross entropy for a soft target
  based on the highest original descendant score in each group.
  Temperature .015. Average both depths. Use AdamW with weight decay
  .01, 128 warmup steps, peak .0003, cosine decay to .00003 and
  gradient clipping at one.
* **L.** Add the sum of squared differences of means and coordinate
  standard deviations from the raw archive, averaged over depths.
  Population variance with epsilon 1e−8, coefficient one.
* **M.** For each update partition the 256 quartets randomly into
  85 kept as raw passages, 85 split into pairs and 86 left as
  quartets. Apply the same two ranking targets to 340 + 170 + 86
  disjoint candidates. Every leaf contributes once. Mix this loss
  equally with the shared loss. Use seeds 6210 for assignments and
  6211 for the fixed development layout. This gives far more raw
  competitors than a real lone window. No arm trained a third merge
  or trained directly on incomplete groups.

Choose the checkpoint with lowest **shared** development loss at
steps 16, 64, 128 and multiples of 256. This can miss a checkpoint
with better calibration. No public result selected a checkpoint.

| Method | Initial loss | Best loss | Step | Fit on RTX 3090 |
|---|---:|---:|---:|---:|
| C, archived | 2.13636 | 1.87874 | 4,096 | 53.7 s |
| L | 2.13636 | 1.80839 | 3,584 | 60.8 s |
| M | 2.13636 | 1.85614 | 2,048 | 58.3 s |

L's auxiliary penalty rose from .02536 to .03884 relative to its
own initialization. Its smaller score shift is a comparison with
trained C. M's auxiliary loss fell from 2.03412 to 1.77463.
Identical initial losses alone would be a weak control because the
head starts at zero. We also checked seeds, construction, input and
schedule hashes, learning rates, selection curves and saved weights.

All 25 [setup requirements](../tasks/00609-e5-repair.json) passed
before fitting. On 256 probes per split, frozen E5 ranked the correct
window first 248 / 230 / 244 times against 0 / 1 / 0 after rotating
cues. Required minimums were 5% accuracy and a four-point advantage.
We required exact agreement on planted labels, candidate coverage,
damaged cases, moment fixtures, frozen inputs, ties and partial
groups at 27 lengths, plus four real histories including both extremes
of lone-window rank. Gradients were finite through both merges.

The open replay checked 18,185 rankings across 3,637 requests,
including scores, evidence addresses, timing boundaries and charged
comparisons. The original A and C rankings and work matched F619.
The hybrid top choices matched A and both lower matrices matched C.
An independent sort replayed 42,195 held-out rankings, including all
8,439 hybrid top lists. We checked F620's two controls, matched all
singleton margins between diagnostics and actual search inputs, and
recomputed the paired article intervals. The replay shares frozen
forward passes and the similarity ordering with search.

The first open process exited with status 143 after saving the
public rankings. We kept its partial logs separately and repeated
only frozen evaluation. All 3,521 earlier question records matched
apart from timing. A subsequent audit looked for the aggregate name
`best_A_top` in individual traces. We corrected it to `best_top` and
reran the audit and page without changing results. All reported
timings come from the completed replay.

## Reproduce

[Plan](../tasks/00609-e5-repair.md) · [Setup](../dev/e5_memory/repair_gate.py) · [Tests](../dev/e5_memory/test_repair.py) · [Training](../dev/e5_memory/repair_learn.py) · [Builders](../dev/e5_memory/repair.py) · [Shared network](../dev/e5_memory/routing.py) · [Article test](../dev/e5_memory/trial_transfer.py) · [Open replay](../dev/e5_memory/trial_open.py) · [Geometry](../dev/e5_memory/repair_geometry.py) · [Audit](../dev/e5_memory/repair_audit.py) · [Page](page.py) · [Makefile](Makefile)

Use the [frozen replay instructions](../../MEMORY_EVAL.md#compare-mixed-depths-and-alignment)
for CPU evaluation. For a fresh fit install the same F615 vectors,
F619 matrices and checkpoints, F620 results and F611 open sources.
The recorded run used PyTorch 2.10.0+cu128 and GPU 0. We used
local copies of the pinned F615 vectors and F619 matrices. Override
`SHORT` and `WORK` with absolute paths to do the same.

```bash
make -C llm-fundamentals/00621-e5-repair all OUT="$(mktemp -d)"
./lab status repairs621
```

The [output folder](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/)
contains qualification, both curves, trained weights, training hashes,
the per-question traces under `open/`, transfer arrays, geometry,
audit and dashboard. The [run logs](/home/user/data/research/llm-fundamentals/exp_00621/logs/)
include the interruption. Code commits are `dfe6760f`, `20ec23dd`,
`02e3ee0f`, `bb3c1bfa` and `23464fdd`.

## Next test

Keep the hybrid's top and quartet choices exactly fixed. Replace
only its final pair scores with A's normalized means. This would
use a learned summary only for the middle decision. Compare against
both H and A at the same search budget. Check the ten lost and five
gained cases separately, then all other questions and the article
test. This is a proposal. The missed cases informed it, so any
improvement would need confirmation on fresh histories.
