# F616 · Read the four windows together for the third level

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00616/001_direct/index.html) · [Plan](../tasks/00604-e5-direct.md) · [Short windows](../00615-e5-short/README.md) · [Original pairs](../00614-e5-pairs/README.md) · [Original scan](../00612-e5-retrieval/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00616/001_direct/)

**A direct ABCD summary saved 42.3% of comparisons over the short
two-level search.** Similarity grouping found all required sessions
on 390 of 470 LongMemEval questions, down from 392. Chronological
grouping went from 382 to 381. Both kept more than 96% of their own
earlier successes. The original 480-token scan is a strong alternative.
It got 392 with fewer comparisons, less storage and a lower cached
median than either new method.

**Verified 1 January 2027** · Retrieval and encoder `9e2e1b7f`,
independent checks `326b0163`, window trace and page `8f8aacc9`. Reproduction tag
`exp/00616`. Open evaluation of source retrieval. Only MQAR uses a
scripted reader to check an answer.

## LongMemEval S

All@4 needs every annotated session in up to four distinct returns. Any@4
needs at least one. We include all 470 questions with support, even
the 14 that require more than four sessions. All systems returned
records for the 30 questions with no support. These count toward work
and give no evidence of successful abstention. The comparison uses
the same 500 histories, cutoffs, queries and labels throughout.

| Method | Content window | Any | All | Scored vectors | Cached p50 ms |
|---|---:|---:|---:|---:|---:|
| Original flat | 480 | 455 | 392 | 133,692 | .233 |
| Time pairs | 480 | 443 | 365 | 74,957 | .212 |
| Similarity pairs | 480 | 442 | 374 | 74,961 | .184 |
| Short flat | 120 | 462 | 407 | 503,731 | .663 |
| Time pairs | 120 | 452 | 382 | 259,989 | .402 |
| Similarity pairs | 120 | 459 | 392 | 259,989 | .431 |
| Time ABCD | 120 | 454 | 381 | 150,105 | .383 |
| Similarity ABCD | 120 | 451 | 390 | 150,112 | .380 |

**Both orders passed the planned test.** Each had to keep 90% of its
own short pair successes while scoring at most half as many vectors
as the short scan. The third level used 29.8% of the short scan work.
Against the original flat scan it needed 12.3% more comparisons.
The short flat scan still wins on absolute complete retrieval.

| ABCD order | Kept from short pairs | New | Lost | Kept from short flat | Kept from original flat |
|---|---:|---:|---:|---:|---:|
| Time | 368/382 (96.3%) | 13 | 14 | 372/407 | 363/392 |
| Similarity | 377/392 (96.2%) | 13 | 15 | 381/407 | 370/392 |

For the 170 questions with one required session, time changed from
158 to 160 complete and similarity from 162 to 159. For the 300 with
several required sessions, time went from 224 to 221 and similarity
from 230 to 231. On the 18 requiring four sessions the direct methods
found complete support on 6/18 and 3/18 respectively. Among the direct
runs, 27 successes were unique to similarity and 18 unique to time.
Those counts do not tell us which order to choose for an unseen query.

### Keeping a session can hide the loss of its best window

Across all 470 eligible queries the chronological top groups still
contained every required source on 436, then 392 after selecting
pairs and 381 after ranking. The analogous similarity counts were
464, 414 and 390. For the F615 successes lost by adding ABCD, count
each question once at the first stage missing any required session.

| ABCD order | At group selection | At pair selection | At final ranking | Total lost |
|---|---:|---:|---:|---:|
| Time | 6 | 7 | 1 | 14 |
| Similarity | 0 | 12 | 3 | 15 |

**Post hoc check of the 29 losses.** We replayed the old and new
rankings and traced the sessions missing from the new return. For
each missing session we found its highest-scoring window among those
actually opened by F615. Ties count if any tied window survived.

* Similarity ABCD retained some text from every missing session on
  all 15 losses. On 14 of 15 it had already discarded the strongest
  previously opened window of at least one missing session.
* Time ABCD retained some text from every missing session on eight
  of 14 losses. On all 14 it had dropped at least one such strongest
  window. In both orders combined, session coverage alone would miss
  much of the change in what the lower levels could score.

This trace conditions on losses. It cannot tell how often dropping
a strong window is harmless or which change would restore a success.
The strongest E5 match need not contain the answer.

| Order | ABCD comparisons | Pair comparisons | Window comparisons |
|---|---:|---:|---:|
| Time | 126,120 | 15,986 | 7,999 |
| Similarity | 126,120 | 15,993 | 7,999 |

Time returned fewer than four distinct addresses on 189 questions,
up from 141 with two levels. Similarity did so on 24, up from 23.
Many windows from the same session can occupy the short list. A
required source can survive through a weaker window even after the
strongest window disappears. The stage breakdown counts the first
missing **address** and cannot identify the exact window responsible.

| Three levels | Cached p95 ms | Total writes ms | Mean bytes returned |
|---|---:|---:|---:|
| Time | .465 | 8,076 | 43,411 |
| Similarity | .454 | 25,350 | 51,480 |

### Work, space and construction

For `n` windows the top lookup scores `ceil(n/4)` vectors before the
bounded lower search. Total search work still grows linearly. CPU
queries use cached passage and question vectors. Writes rebuild the
snapshot, including similarity order when applicable. These figures
exclude encoder time, disk archive verification and generation.
The timings are separate observations on the same machine.

The dense arrays of a working index use 3,088 bytes per visible window
for the float32 vector, owner and position. Add 6,152 bytes per pair
for its float64 vector and earliest position, and 3,080 bytes per top
group for a float32 vector and earliest position. For a LongMemEval
history the mean is 6.66 MiB, up from 5.92 for short pairs and 2.96 for
the short scan. This excludes Python objects, raw text, cached input
rows and temporary arrays.

Across both orders and all inputs the preparation pass reconstructed
441,378 groups in 82.2 seconds, including the lower-level verification.
It saw 325,071 unique inputs, with 129,033,901 tokens including wrappers.
The single RTX 3090 encoded these in 433.7 seconds including flush. The
pinned model used fp16 weights and fp32 pooling. The float32 ABCD
matrix occupies 998,618,112 bytes plus its header, with a separate
23,944,145-byte lookup index. Both methods share this offline cache.
Incremental maintenance and trained compression remain untested.

## Other checks

| Panel | Eligible | Time any / all | Similarity any / all |
|---|---:|---:|---:|
| MuSiQue dev | 2,417 | 2,275 / 632 | 2,276 / 623 |
| LoCoMo-Plus Cognitive | 401 | 42 / 2 | 35 / 1 |
| NoLiMa host 16 | 58 | 42 / 42 | 42 / 42 |
| NoLiMa host 256 | 58 | 14 / 14 | 14 / 14 |
| NoLiMa isolated 16 | 58 | 18 / 18 | 18 / 18 |
| NoLiMa isolated 256 | 58 | 6 / 6 | 3 / 3 |

* MuSiQue has only 20–49 windows per query. Every top group opened.
  All 2,417 rankings in each order matched F615 exactly while adding
  18,100 comparisons per order. Both found complete evidence on only
  four of 405 four-hop requests. The small LoCoMo-Plus counts also
  show little ability to recover all sources.
* Rotating the isolated NoLiMa cues left one hit at size 16 and none
  at 256 in each order. Time fell from eight to six at 256 with intact
  cues. These are 58 cases at each size and host wording varies.
* Exact MQAR copying with evidence fell from 20 to 19 of 24 for time
  and stayed at 21 for similarity. Across three local sizes each order
  recovered all evidence on six of six bridges, twelve of twelve
  eligible revisions and three of nine chains. Time got six of six
  constraints and similarity five. These are small diagnostic checks.

## Construction and controls

The same frozen E5-base-v2 encoder sees all the selected text at
once. [F615](../00615-e5-short/README.md) reduced the content window
from 480 to 120 WordPieces and the overlap from 32 to eight. Each pair
AB or CD keeps its F615 vector, a normalized sum of the window vectors.
ABCD gets one new vector directly from the original token IDs.

1. Order visible windows by time or by the same F444 similarity
   permutation as F615, using seed 610. Consecutive pairs stay fixed.
   Each two consecutive pairs form one group. Keep the unpadded tail.
2. Within a group read the members in source order. Drop the eight
   shared tokens only at a genuine adjacent boundary of the same
   record. Separate records and gaps with E5's separator ID. Omit
   all material between disjoint spans. Contiguous ABCD covers up to
   456 content tokens. Four disjoint windows need at most 487 tokens
   including separators, prefix and special tokens. No truncation.
3. Run E5 once per distinct payload and retain the normalized
   masked mean. A duplicate payload reuses the vector. Every original
   occurrence has its own address and counts toward work. No question
   or annotation enters these summaries. Only visible records at the
   current cutoff participate in a lookup.
4. Score all ABCD vectors with the unchanged F612 query. Open 16 groups
   at most and score their children. From these choose up to eight
   pairs and score their original windows. Ties favor earlier windows.
   Return the first four distinct record addresses. The upper pass
   bounds later work at 32 pair and 16 window comparisons, with fewer
   for partial groups. Every group opens for up to 64 windows.

On LongMemEval the two orders each produce 126,120 groups, including
373 incomplete groups. Their inputs are quite different.

| Order | Contiguous within one session | Gaps within one session | Several sessions |
|---|---:|---:|---:|
| Time | 108,711 | 0 | 17,409 |
| Similarity | 504 | 13,185 | 112,431 |

In the similarity order the top vector usually represents a collection
of excerpts. Both orders preserve the membership and pair scores from
their own short reference. Changing the order changes the text and the
competitors. The comparison to F615 adds both direct encoding and an
extra pruning decision. We have no pooled ABCD arm here.

## Verification

The pinned F611 inputs passed the source, scoring and damaged controls.
For all 18 local histories, 3,434 public histories and 116 fixed
histories the lower-level reconstruction reproduced both F615 rankings,
window counts and read counts. The copy panel reuses the local MQAR
histories. We checked all four input digests. On the first history in
each family and size, 182 exhaustive upper lookups preserved both
orders' F615 rankings and all lower vectors. The only added reads were
the top vectors. A fixture that rolled only the top vectors hid a
previously selected target. Additional fixtures covered cutoff changes,
ties, gaps, shared spans, incomplete groups and duplicate addresses.

The 24 precision checks, including actual inputs, had minimum cosine
0.99999916 between individual fp32 outputs and a padded fp16 batch.
The first planted clue overlapped the end of C by eight tokens.
In a stricter check the first 344 content IDs, covering A, B and C,
stayed fixed. Changing just the final 112 tokens reduced the query
cosine from .808 to .737 in both precisions. The independently
tokenized source records matched all 57,130,348 original WordPieces.

A separate CPU implementation rebuilt group inputs, rankings, scores
and costs from saved vectors. It matched 7,274 rankings across all four
panels and both orders. It shares the F444 permutation, original suite
loaders and vector files. All 2,583 fully opened queries per order
matched F615, including the repeated MQAR copy panel. A separate review
of the eight public query logs confirmed the paired counts and work.
Both archived ABCD files passed their hash checks. The topic tests
passed before and after scoring.

**Next proposal** · Keep these exact groups and widths. Compare the
direct E5 parent with a normalized sum of its two child summaries.
Measure the survival of each previously winning window as well as
the session, including successes and failures. If pooling does as
well, it would save the extra encoder pass. The result here leaves
that question open.

## Reproduction

[Makefile](Makefile) · [Grouping and retrieval](../dev/e5_memory/quads.py) · [Time](../dev/e5_memory/quad_time.py) · [Similarity](../dev/e5_memory/quad_group.py) · [Encoder](../dev/e5_memory/quad_encode.py) · [Setup checks](../dev/e5_memory/quad_check.py) · [Fixtures](../dev/e5_memory/test_quads.py) · [CPU replay](../dev/e5_memory/verify_quads.py) · [Pairing and costs](analysis.py) · [Window trace](windows.py) · [Page](page.py)

Use the [suite setup](../../MEMORY_EVAL.md) and F612 through F615
archives. The topic venv used PyTorch 2.10.0+cu128, Transformers
5.2.0 and NumPy 2.4.2. From the repository root use fresh outputs.

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00615/vectors" "$work/short"
cp -r "$base/exp_00612/frozen_e5" "$work/model"
TMPDIR=/dev/shm make -C llm-fundamentals/00616-e5-direct all \
  SHORT="$work/short" MODEL="$work/model" TOP="$work/top" \
  OUT="$base/exp_00616/reproduction"
```

The original ran these targets in stages. The top vectors and their
exact input index are archived under `exp_00616/vectors`. See
`001_direct/meta.json` for hashes and encoder costs, `qualification.json`
for checks, `lost_windows.json` for the post hoc trace, each panel's `visited.jsonl` for source addresses, and
`summary.json` and `changes/` for matches and losses. The open test
used no training, generative reader or closed exam.
