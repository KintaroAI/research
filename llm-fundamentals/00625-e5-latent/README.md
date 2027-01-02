# F625 · Can predicting a missing paragraph teach a better memory tree?

[Explore the results](/home/user/data/research/llm-fundamentals/exp_00625/001_latent/index.html) · [Data and checkpoints](/home/user/data/research/llm-fundamentals/exp_00625/001_latent/) · [Plan](../tasks/00613-e5-latent.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative on the planned test, promising on final article search.**
Predicting the true gap recovered 5,058 passages at the unseen depth.
Predicting a different gap in the same article recovered 5,074.
At the final four, the true target gained 35 over this control and
43 over the previous geometry penalty. The gain did not transfer to
conversation memory. Keep simple averaging there.

Verified 1 January 2027. Tag `exp/00625`. Fits and transfer at
`5dd27c45`, [independent recount](../dev/e5_memory/latent_audit.py)
at `347d95bd`. One RTX 3090, one seed, open data.

## What learns?

Reuse the [F619 retrieval objective](../00619-e5-routing/README.md).
Each update uses 128 questions over a 1,024-window archive, grouped
by similarity before seeing the questions. Train two merges only.
At each merge give equal weight to the documented answer and the
distribution of maximum original-window scores at temperature .015.
All mergers see frozen E5-base-v2 vectors. A takes normalized sums.
C is the original 223,296-parameter residual Transformer. H uses C
to build the lower levels and A at the top. L adds a mean and
standard deviation penalty as in [F621](../00621-e5-repair/README.md).

The new models share C's initialization, retrieval stream, 4,096
updates, AdamW schedule and evaluation checkpoints. Each also gets
the same 128 extra contexts per update. Their four visible vectors
are taken in document order from two paragraphs before and two
after a gap. No question or similarity sort chooses the neighbors.
The shared Transformer merges four vectors into two and then one.
A separate 372,000-parameter [predictor](../dev/e5_memory/latent_fit.py)
maps that summary through 96 hidden units into four residual vectors.
It is discarded for search. Train on mean cosine distance to frozen
targets after subtracting the training E5 mean. Add that loss with
weight one to retrieval. The three variants change only the targets.

* **J** predicts the missing center in each slot. This is a
  JEPA-inspired prediction task with a fixed target encoder.
* **S** predicts a different center within the same article, displaced
  halfway through its eligible centers. Every center appears just as
  often. The shifted target is absent from all four visible slots.
* **R** reconstructs the four visible embeddings in order. The merger
  is symmetric within each pair. Score both given order and best
  one-to-one assignment to separate coverage from order.

[Context construction](../dev/e5_memory/latent_context.py) uses
each paragraph's first available answer-aligned window. Drop reused
positions, require five consecutive representatives and at least
six valid centers per article. There are 13,684 / 1,707 / 1,693
contexts in training / development / test. This is a biased sample
of article text. A missing target can be visible in other examples.
No article crosses splits.

## Does the model recognize the missing paragraph?

For each of 1,693 held-out gaps compare the true paragraph with a
displaced one from the same article. Average the four output cosines
before scoring. Also test the centered quartet vector directly. The
head is a diagnostic, never an input to the search below.

| Method | Direct choices correct | With predictor | True cosine | Displaced | Visible, ordered / best |
|---|---:|---:|---:|---:|---:|
| A | 1,368 | — | .4971 | .3734 | .7011 / .7011 |
| C, H | 1,325 | — | .3099 | .2279 | .4659 / .4659 |
| L | 1,365 | — | .4431 | .3310 | .6514 / .6514 |
| J | 1,334 | 1,344 | .5028 | .3844 | .6582 / .6582 |
| S | 1,348 | 1,186 | .4160 | .3457 | .5468 / .5468 |
| R | 1,325 | 1,365 | .4992 | .3741 | .7078 / .7100 |

Cosines use the predictor where present. J's slightly higher average
true similarity than A came with higher displaced similarity too.
The best visible reconstruction was R. Direct quartet scores for S
were stronger than its own predictor. Do not infer factual recall,
word order or reasoning from these two-way comparisons.

The [geometry probe](../dev/e5_memory/latent_test.py) uses 384
matched paths and within-archive centering as in F620. At the unseen
third depth, effective dimension was 30.7 for A, 70.6 for C, 67.3
for L and 66.6 / 62.1 / 71.4 for J / S / R. Their total centered
variances were .106, .601, .535, .792, .719 and .759 respectively.
The original passages had dimension 91.2 and variance .321.
None collapsed to one vector. A nonconstant output can still select
the wrong branch or score a lone original passage too highly.

J's predictor trailed the direct average by 24 correct choices
(95% interval −2.44 to −.40 percentage points), trailed R by 21
and beat S by 158. The intervals resample 44 articles 20,000 times
with seed 625. The apparent improvement of ten choices over J's own
summary has an interval crossing zero.

## Search on held-out articles

Test each merge **independently** by keeping enough groups to cover
16 original positions. At merge three that means opening just two
octets out of 128. This is the planned test of generalization to an
untrained depth. The **live** search has a larger first allowance.
It scores 128 octets and keeps 32, then scores 64 quartets and keeps
16, scores 32 pairs and keeps eight, then scores 16 originals. Total
240 comparisons in an archive of 1,024. Both tests use the same 8,439
questions, one required passage each. All 44 test articles are disjoint
from training. Full scan recovered 8,154.

| Method | Independent 1 → 2 → 3 | Live survivors at first → middle → last cut | Top four | Flat hits retained |
|---|---:|---:|---:|---:|
| A | 8,034 → 6,578 → 4,415 | 8,167 → 7,909 → 7,770 | 7,703 | 7,676 |
| C | 8,198 → 7,126 → 4,185 | 8,010 → 7,948 → 7,851 | 7,743 | 7,716 |
| H | 8,198 → 7,126 → 4,415 | 8,167 → 8,086 → 7,986 | 7,888 | 7,859 |
| L | 8,172 → 7,047 → 4,973 | 8,264 → 8,120 → 8,002 | 7,905 | 7,872 |
| J | 8,194 → 7,153 → 5,058 | 8,265 → 8,165 → 8,048 | **7,948** | 7,922 |
| S | 8,173 → 7,076 → **5,074** | 8,273 → 8,133 → 8,014 | 7,913 | 7,886 |
| R | 8,201 → 7,141 → 3,670 | 7,659 → 7,607 → 7,534 | 7,439 | 7,399 |

**Primary test missed.** J needed positive lower bounds over A, C,
R and S at merge three. Its lead over A, C and R was clear, but
S matched J there. R had the highest score at the first merge and
the lowest at the unseen one. A good reconstruction training loss
does not establish that a vector will remain searchable after reuse.

| J versus | Unseen merge net | 95% in pp | Final gained / lost | Final 95% in pp |
|---|---:|---:|---:|---:|
| A | +643 | +6.39 to +8.96 | 338 / 93 | +2.15 to +3.66 |
| C | +873 | +8.81 to +11.95 | 273 / 68 | +1.80 to +3.13 |
| H | +643 | +6.39 to +8.96 | 148 / 88 | +.23 to +1.20 |
| L | +85 | +.18 to +1.78 | 102 / 59 | +.26 to +.77 |
| S | −16 | −.95 to +.58 | 82 / 47 | +.11 to +.72 |
| R | +1,388 | +14.25 to +18.68 | 564 / 55 | +4.79 to +7.36 |

Intervals are percentage points, from 20,000 paired article draws
with seed 619. They omit training-seed variability, shared distractor
dependence across articles and multiple comparisons. The reader
never uses the training-only predictor.

**Where did the 35-question final lead over S come from?** J was
eight behind S after the live top selection. It led by 32 after
choosing quartets, by 34 after choosing pairs, then by 35 after
ranking. These are different paths. A causal attribution to a single
layer would require fixing earlier choices. Against L, J gained 43
final returns. This is useful evidence for article search and a
secondary result. It does not establish an advantage of the true
target at the unseen merge.

[The article check](../dev/e5_memory/latent_transfer.py) replayed
all 59,073 tree rankings and required 33 arrays to match F621 exactly.

## Do the gains survive a change of task?

[Open evaluation](../dev/e5_memory/latent_open.py) carried all seven
methods through the same 3,637 queries, including 500 LongMemEval
histories. Of those, 470 have supporting evidence, 14 require more
than four records and 30 have none. Keep the 14 in the denominator.
Use fresh histories at each request and count work across all 500.

| Method | All | Any | One / multiple | Comparisons | Candidate records | Fewer than four | Singleton wins / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | **388** | 454 | 159 / 229 | 119,168 | 7,999 | 19 | 0 |
| C | 379 | 453 | 158 / 221 | 118,699 | 7,916 | 10 | 64 |
| H | 383 | 454 | 158 / 225 | 119,141 | 7,991 | 12 | 0 |
| L | 377 | 451 | 156 / 221 | 118,777 | 7,945 | 12 | 49 |
| J | 383 | 454 | 157 / 226 | 118,959 | 7,936 | 8 | 64 |
| S | 372 | 450 | 156 / 216 | 118,610 | 7,867 | 2 | 64 |
| R | 369 | 453 | 156 / 213 | 118,893 | 7,936 | 9 | 64 |

No new fit reached 390 with fewer than 133,692 comparisons. J gained
six and lost eleven against A, a net −5 with a paired 95% interval
of −13 to +3 questions. Against S the net was +11 (+2 to +21).
The intervals resample eligible requests 20,000 times, seed 625.
The singleton column counts positive margins of the lone window at
the top selection. This inherited bias was present for every new fit.
J kept all evidence among visited candidates in 409 cases against
414 for A. Both then lost 26 during ranking.

For J and A mean preparation took 56.6 and 43.5 ms per history.
Median lookup took .337 and .327 ms, p95 .604 and .567 ms. Mean
returned bytes were 51,484 and 51,033. These local CPU timings use
cached vectors and exclude encoding.

| Complete sets | A | C | H | L | J | S | R |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuSiQue / 2,417 | 623 | 634 | 634 | 630 | 633 | 636 | 635 |
| LoCoMo-Plus / 401 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| NoLiMa at 16 / 58 | 42 | 42 | 42 | 42 | 42 | 42 | 42 |
| NoLiMa at 256 / 58 | 15 | 18 | 18 | 16 | 17 | 18 | 18 |
| Fixed NoLiMa at 16 / 58 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| Fixed NoLiMa at 256 / 58 | 3 | 6 | 6 | 6 | 6 | 6 | 6 |
| MQAR at 16 / 8 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| MQAR at 256 / 8 | 7 | 7 | 7 | 6 | 7 | 6 | 7 |
| MQAR at 4,096 / 8 | 7 | 5 | 7 | 6 | 7 | 6 | 6 |

These are reused diagnostics. The fixed NoLiMa and copy controls
are distinct from public requests. Complete evidence measures
whether a reader could see the evidence. Answer quality is unknown.

## Training cost and reproducibility

One RTX 3090. PyTorch 2.10.0+cu128. Shared retrieval seed 619, auxiliary
seed 625. Keep the original AdamW peak learning rate .0003, 128 steps
of warmup, cosine decay to .00003, weight decay .01 and norm clipping
at one across the merger and predictor together. Select on the mean
development retrieval loss only. All three chose step 4,096.

| Model | Development retrieval | Auxiliary start → selected | Fit seconds | Peak allocated MB |
|---|---:|---:|---:|---:|
| C, archived | 1.878744 | — | — | — |
| J | 1.872179 | .48180 → .47812 | 93.5 | 451 |
| S | **1.840136** | .59055 → .61616 | 92.3 | 451 |
| R | 1.878978 | .28564 → .28011 | 94.8 | 450 |

S's auxiliary development loss worsened despite its best retrieval
loss. This is a weak control for successful prediction of a displaced
paragraph, but a useful control for changing the training gradients.

Run from the root with the pinned F615 vectors, F619 training data
and F619 and F621 results. Allow a fresh local directory.

```sh
fresh="$(mktemp -d)"
make -C llm-fundamentals/00625-e5-latent all OUT="$fresh"
```

The [26 preflight checks](../dev/e5_memory/latent_gate.py) included
disjoint splits, independent context reconstruction, all target
self-matches and displaced controls. Replacing the hidden inputs with
invalid values left the actual predictions unchanged for 128 disjoint
examples. Both merges and the predictor received nonzero gradients.
The frozen targets received none. Four real histories passed work,
rank and full-opening checks including a singleton. Scope stops at
one training seed, three merges, one frozen encoder and the open suite.
No evaluation of long-run stability, no answer generation on public
evidence and no closed exam.

## Next decision

Keep J as an article candidate. Freeze parent choices and replace
one selection at a time to locate the source of the later gain.
Repeat on fresh articles before promotion. For multi-fact retrieval
first test whether an earlier return gives a useful second cue.
