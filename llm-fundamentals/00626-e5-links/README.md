# F626 · A second search cue from the first paragraph

[Explore gains and losses](/home/user/data/research/llm-fundamentals/exp_00626/001_links/index.html) · [Data](/home/user/data/research/llm-fundamentals/exp_00626/001_links/) · [Plan](../tasks/00614-e5-links.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Complete evidence rose from 633 to 835 of 2,417 questions.**
Following a name from the first result repaired 209 misses and
broke seven successes on MuSiQue-Ans dev. It beat all three planned
controls. Most of the improvement came from two-step questions.
Only nine of 405 four-step questions had all the evidence.

For example, a question asks for the county containing William W.
Blair's birthplace. The first result about Blair mentions Holley,
New York. The second cue put the Holley paragraph into the four
results, displacing Port Blair. The question never named Holley.
This gives a reader a chance to answer. We did not test an answer model.

## What the search sees

Reuse the [F612](../00612-e5-retrieval/README.md) E5-base-v2 vectors
and the [official order](../dev/memory_eval/musique.md). Each history
contains 17–20 supplied paragraphs. Score every window, 480 WordPieces
with 32 overlap. Keep the best score for each paragraph and the top
paragraph as anchor. The [policy](../dev/e5_memory/links.py) sees only
the query, ordering and visible records. It considers one representative
per normalized title, the first in E5 order. Exclude all matches to the
anchor's title. Drop a trailing parenthetical qualifier, case-fold Unicode
and require a contiguous match of whole words including an informative
word. Other paragraphs remain individually available in E5 order.

* **Flat** takes the original first four.
* **Question** promotes titles in the question.
* **Link** promotes titles in the anchor body that the question omits.
* **Shift** preserves every incumbent and its exact slot in Link. Rotate
  the promoted outsiders halfway through the eligible outside titles,
  then fill the vacated slots in E5 order. This changes which documents
  come in while matching how many and which original paragraphs leave.

Promotions preserve E5 order within each group. Fill the remaining
slots by the original ordering. No trainable parameters. Save
[rankings](../dev/e5_memory/links_rank.py) and their hash before
[scoring](../dev/e5_memory/links_score.py). The procedure neither sees
nor emits an answer. It receives no support labels, graph or decomposition.

## How much evidence came back?

| Method | Two / 1,252 | Three / 760 | Four / 405 | All / 2,417 | Any | Supporting records / 6,404 |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 524 | 104 | 5 | 633 (26.19%) | 2,273 | 3,654 |
| Question | 527 | 112 | 8 | 647 (26.77%) | **2,321** | 3,795 |
| Link | **692** | **134** | **9** | **835 (34.55%)** | 2,272 | **3,916** |
| Shift | 519 | 102 | 5 | 626 (25.90%) | 2,262 | 3,614 |

All required sources were in the supplied pools. No missing or
over-budget cases. The same anchor was correct for 1,794 questions
across all methods. With an incorrect anchor, four-step requests
cannot fit the other four sources. With a perfect choice of the
remaining three slots, 2,287 requests could have succeeded.

| Link versus | Gained | Lost | Net | Paired 95% interval in percentage points |
|---|---:|---:|---:|---:|
| Flat | 209 | 7 | +202 | +7.23 to +9.53 |
| Question | 215 | 27 | +188 | +6.58 to +9.02 |
| Shift | 209 | 0 | +209 | +7.54 to +9.80 |

Resample the 2,410 normalized question clusters 20,000 times, seed
626. Every lower bound exceeded zero. Shared entities and similar
paragraphs can correlate different questions. The intervals describe
this collection. The data has already informed other experiments.

## Did the new paragraph follow an actual dependency?

After ranking, map the 3,987 decomposition references to directed
edges between official paragraph addresses. Of 1,549 outgoing edges
from the first result, 414 had a matching title cue and 267 brought
in a new paragraph. Of 340 incoming edges, ten had a cue and four
brought in a new paragraph. **197 of the 209 repairs** used a new
forward neighbor. Only one used a new reverse neighbor. This
diagnostic uses annotations unavailable to the search.

* 734 anchors produced a cue. The top four changed order on 604
  questions and changed membership on 467. Of 503 entrants, 321
  were supporting records. Promotions removed 59 supporting records.
  Shift produced zero colliding entrants and matched the other 1,950 sets.
* The original four plus the cues contained all required records
  for 223 additional, feasible requests. Choosing perfectly from
  this union could repair only 14 more than Link, in addition to
  protecting the seven losses. Other misses need new candidates.
* When the anchor was correct, Link improved 573 to 768 (+198, −3).
  When it was wrong, it improved 60 to 67 (+11, −4). Any evidence
  fell by one overall. The primary gain is completing sets after a
  good start. A question-based cue helped more with finding any source.

## What did it break?

Five losses were two-step and two were three-step. In two, the displaced
paragraph shared the anchor's title. The episodes about a television
series and about the Korean War show why paragraph identity still matters.
The remaining replacements were Australian Open for a Valencia doubles
record, a character for a Batman film, one Bourne title for another,
Medina for the Battle of Palembang, and Russian language for a Soviet
Union record. Several are topically plausible. The seven changes are
losses against the official evidence even if another source could answer.

## Cost and checks

All four outputs share one complete ranking and the same candidate
computations. One run scored 48,320 vectors from 48,315 records,
checked 45,898 non-anchor addresses and compared 42,084 distinct
eligible names to both texts. Source preparation saw 25,336,001 UTF-8
bytes including 900,620 title bytes. The second cue consumed another
1,125,224 anchor body bytes. Returned bytes were 4,939,979 for Flat,
4,947,862 for Question, 4,997,250 for Link and 4,925,407 for Shift.

On a single CPU thread, median and p95 in microseconds were 106 / 124
for initial setup with cached vectors, 79 / 95 for preparing titles,
43 / 56 for a separate Flat call and 92 / 133 for full ordering plus
all promotion policies. The last measurement includes 53 / 93 for the
cue processing itself. The Flat call immediately precedes the shared
ranking. Cache warming and Python overhead limit timing comparisons.
This is full candidate access with precomputed keys. No logarithmic
scaling claim follows.

The [preflight](../dev/e5_memory/links_gate.py) reproduced every
original ranking and score, and checked deleting each first support.
All 128 controlled swaps in each of two order conditions brought in
only the newly named destination. Title-free fallback preserved all
24 literal copies and 20 E5 copies. Fixed NoLiMa gave 16 and five
intact hits at sizes 16 and 256 against one and zero after rotation.
[Independent replay](../dev/e5_memory/links_audit.py) reconstructed
the complete orders from pinned vectors, checked all cues and
promotions, and recounted the primary outcomes, work and edges.

Verified 1 January 2027, tag `exp/00626`. Ranking at `97582eab`,
analysis at `089c152a`. No training or closed exam. From the root
with the F612 cache and open sources present, run

```sh
make -C llm-fundamentals/00626-e5-links all OUT="$(mktemp -d)"
```

**Next.** Preserve this first hop as a reference. Test whether a
second, bounded expansion adds actual evidence over using the same
reads on other initial hits. Verify on a fresh collection before
generalizing to a growing archive. First qualify a reader that can
combine remembered evidence with something learned later.
