# F543 · A content tree helped predict continuous text after an interruption

**Deployment, evidence and comparison budget passed.**
[Plan](../tasks/00531-recsa-continuous.md) · [Checks](../tasks/00531-recsa-continuous.json)
· [Story construction](../dev/recsa_contstory.py) · [Exposure checks](../dev/recsa_contcheck.py)
· [Search](../dev/recsa_contindex.py) · [Reader](../dev/recsa_contread.py)
· [Pilot](../dev/recsa_contpilot.py) · [Scoring](../dev/recsa_contmeasure.py)
· [Run](../dev/recsa_continuous.py) · [Tests](../dev/test_recsa_continuous.py)
· [CPU audit](../dev/audit543.py) · Source `a8faa5f5` · Tag `exp/00543`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00543/001_continuous/verified.json)

**Without being told when to look, the protected tree saved
.01548 bits per subword after an interruption. It retained
90.25% of the protected scan's gain at 12.81% of the locator
comparisons.** That works out to 1.98 bits per 128-ID passage.
For intact stories retrieval made predictions slightly worse,
costing .00065 bits per ID. This falls inside the registered
loss allowance but is a measurable drawback.

| Same 2,048 stories | Interrupted | Earlier text removed | Intact |
|---|---:|---:|---:|
| Baseline Age4, bits/ID | 2.89491 | 2.89527 | 2.45338 |
| Scan, savings | .02098 | −.00279 | −.00899 |
| Tree, savings | .01818 | −.00219 | −.00824 |
| Protected Scan, savings | .01715 | .00459 | −.00080 |
| **Protected Tree, savings** | **.01548** | **.00461** | **−.00065** |
| Protected Tree, 95% interval | [.01464, .01634] | [.00424, .00499] | [−.00086, −.00044] |

Each column scores 262,144 next IDs. Positive savings mean lower
log loss relative to that column's Age4. The gain after an
interruption cleared .001 bits with a positive lower bound.
On both controls the upper bound on extra cost stayed below
.001. That is a mean test. On intact stories the protected
tree made 1,204 of 2,048 passages worse. Even on interrupted
stories it recovered only 3.5% of the gap between interrupted
and intact Age4 costs.

## How much came from the earlier story?

A correct earlier passage cannot explain every gain. After we
removed it, protected retrieval still saved .00461 bits per ID.
The **additional** benefit with the earlier passage present
was .01087 [.01005, .01171] bits per ID. That cleared the
.0005 threshold with positive lower bound. The paired
comparison includes changes to both ranking and reader state.

The 192 locator words repeated from the earlier passage at
only 3,702 positions, 1.41% of the stream. They occurred in
1,371 of the 2,048 stories. Count a repeat when the entire
word occurs in the surviving prefix with its following 24
subwords available. Count a hit when the chosen group of
eight contains any such earlier occurrence. These labels
enter evaluation only.

| Interrupted method | Hits /3,702 | Held-out hits /1,331 | Bits saved per repeat | Familiar repeats | Held-out repeats | Other positions |
|---|---:|---:|---:|---:|---:|---:|
| Scan | 1,220 | 410 | .3103 | .2905 | .3454 | .01684 |
| Tree | 1,096 | 368 | .2859 | .2703 | .3135 | .01435 |
| Protected Scan | 1,220 | 410 | .1821 | .1617 | .2184 | .01479 |
| Protected Tree | 1,096 | 368 | .1678 | .1532 | .1937 | .01330 |

Held-out words were excluded as training centers in F534.
Protected Tree exceeded the .05-bit repeat floor. Those
repeats contributed only .00237 bits per ID, or 15.3% of
the total savings. Other positions can repeat names, function
words and parts of words outside the candidate dictionary.

A descriptive breakdown of the protected tree's selections
helps explain the difference. Mark each aligned group of eight
if it overlaps the original prefix by at least one position.
Separately check whether the actual next ID occurs anywhere in
that group. Each contribution divides the sum of savings in
that row by all 262,144 IDs.

| Selected group | Contains next ID | Positions | Contribution, bits/ID |
|---|---|---:|---:|
| Overlaps original prefix | Yes | 22,918 | .00976 |
| Overlaps original prefix | No | 116,333 | .00381 |
| Elsewhere | Yes | 14,508 | .00125 |
| Elsewhere | No | 108,385 | .00065 |

This highlights an open question. Can regularly spaced anchors
supply equally useful passages without restricting the search
to occurrences of the 192 words? These observed associations
cannot establish that copying caused the improvement.

## Probability, first choices and individual harm

| Layout | First, Age4 | First, raw Scan / Tree | First, protected Scan / Tree | Protected Tree fixed / lost | Raw Tree worst loss |
|---|---:|---:|---:|---:|---:|
| Interrupted | 140,272 | 140,818 / 140,709 | 140,437 / 140,394 | 795 / 673 | 12.09 bits |
| Removed | 140,212 | 140,126 / 140,146 | 140,287 / 140,264 | 678 / 626 | 10.05 bits |
| Intact | 154,331 | 153,939 / 153,985 | 154,275 / 154,286 | 643 / 688 | 8.99 bits |

First counts correct top choices across all 10,000 IDs.
The protection limited every individual loss to .05 bits in
every placement. On interrupted text this cut the number of
losses above .05 bits from 44,299 to zero for Tree. It also
cut the net gain in correct first choices from 437 to 122.

## What the comparison budget buys

| Layout | Scan dots | Tree dots | Tree share | Tree node vectors built | Same group |
|---|---:|---:|---:|---:|---:|
| Interrupted | 261,436,800 | 33,490,233 | 12.81% | 4,708,971 | 67.52% |
| Removed | 261,760,640 | 33,509,550 | 12.80% | 4,733,005 | 60.22% |
| Intact | 261,760,640 | 33,509,550 | 12.80% | 4,733,005 | 60.22% |

Each layout faced a median of 998 eligible positions and 126
tree comparisons per question, with at most 11 tree levels.
Count each scored child, even when the node eventually loses.
Repeated banks are charged separately, although the implementation
reuses identical searches. Tree used less than the 20% cap in
every layout. It cleared the required 65% of the protected
Interrupted scan saving. Its gain above half of that saving
was .00690 [.00640, .00742]. All intervals resample whole
story triplets together, 5,000 draws with seed 5432.

The comparison count excludes constructing the tree, embedding
keys and queries, computing reader states and protecting
10,000 outputs. This is a frozen bank for one 128-ID block.
There is no demonstrated end-to-end speedup or streaming update
bound here.

## A continuous test

[F534](../00534-recsa-words/README.md) showed one question at the
exact moment a target word would repeat. Here both readers predict
**every one of the final 128 IDs** of a story, including punctuation,
subwords and words outside the locator vocabulary. Scoring uses all
10,000 outputs. Each question sees the true earlier text, including
the previous answer. The temporary read changes just that question.
We do not generate text or feed model choices into later steps.

Use open TinyStories shards 46–48. Take 225–512 ID stories and
the last sentence end that leaves at least 64 IDs up front and
160 after it. Exclude duplicate documents, prior F534 documents,
duplicate last-128 sequences and exact matches of these sequences
in F257 training. Select 2,176 stories by seeded shard permutations
and cycling, without screening for any particular target word,
match or model score. Use 128 stories for the pilot and 2,048
for reporting. No closed exam.

Each reporting story gives three 16,385-ID sequences. Questions
at 16,256 through 16,383 predict the next IDs. The final target
never enters the model. The left padding and interruptions use
different F257 training windows per document, starting at 276M
and 351M. These windows are separate from the locator training
and F534 panels. The frozen language model may know the filler.

* **Intact** keeps the original story together at the end.
* **Interrupted** moves the prefix and preceding marker back by
  3,072, 7,168, 11,264 or 15,360 IDs, with filler in between.
  Each shift applies to 512 reporting stories.
* **Removed** replaces the prefix and marker with the original
  filler. The final part of the story stays in place.

All three versions share the locator query at every position.
Intact and Removed also have identical old banks. The intact
story is short enough to remain inside the reader's exact
recent window. In that condition the locator can only bring
in unrelated text. The language model still sees the story.
In Removed the start of that story is unavailable.

## What search can use

Freeze the final Hard locator from F534. Build an index of the
first 15,744 completed IDs at the start of the scoring window.
Index complete occurrences from the same list of 192 words
with 24 available subwords on each side. The key omits its
center. Mask all these words and detected names in both views.
The locator sees the last 32 visible IDs for each query. The
candidate list is a prior. Neither passage class nor information
about whether the next ID repeats enters retrieval.

Scan compares every key with the query. Tree uses
[F444](../00444-recsa-index/README.md)'s balanced content
splits, normalized centroids and width-eight beam, without
rescoring rejected leaves. Both strategies see the same
candidate positions and 128-coordinate embeddings. The
final prediction uses only one winning address per method.

Freeze [Age4](../00516-recsa-transferage/README.md) with its
F435 weights. A temporary opening replaces one old mean
in each layer by eight exact keys and values from the
selected group, moving their rotary positions to ages
128–121. Reuse the causal history for all 128 questions.
Recompute each modified question's own query, key and value
in later layers. Only baseline keys and values from earlier
positions enter later decisions. Score the unprotected and
[F541](../00541-recsa-floor/README.md) distributions separately.
Floor imposes a .05-bit maximum extra cost for each ID at this
history. It requires the baseline and opened forecasts.

## Qualification and replay

Among the 128 separate pilots, 85 had an eligible repeat. Use
the first such repeat of the first 64 of those stories. Opening
the latest eligible earlier use saved .571 bits over Age4 and
.559 bits over a group displaced by 64. Both cleared the
required .10-bit advantage before scoring the reporting set.

A development check with smaller matrices for projecting the
modified queries changed some BF16 outputs by up to .125
logit units. At this scale even small differences could matter.
We kept the original projection shape with zero padding. On
one complete pilot triplet, all 128 offsets × three placements
× three reader calls now matched every logit of separate
single-query calls exactly. Changing unseen tokens at four
cutoffs in every placement left the corresponding output prefixes
unchanged. The search also matched the literal F444 check, and
the protected probabilities matched F541.

Run the [Makefile](Makefile) with a fresh OUT on GPU 0, the
F146 cache, the original open shards and F534's dependencies,
F522, F534 and F541. Run `make test preflight`, inspect and
admit, then `make run verify`. Save source positions, masked
locator vectors and bank boundaries, all choices and counts,
per-ID costs, first predictions, scales, full example logits and
digests of each complete forecast block. Exact replay checks
these outputs in a new process. The CPU verification checks
source placements, rankings, eligibility, all per-position scores
and decisions, and independently recomputes the projection on
saved full examples.

Fresh replay reproduced every saved array and digest.
The independent CPU audit and both development suites passed.
