# F457 · Can a readable past still be found?

**Both tests passed.** [Plan](../tasks/00445-subword-reindex.md)
· [Checks](../tasks/00445-subword-reindex.json)
· [Explore all dates](/home/user/data/research/llm-fundamentals/exp_00457/001_reindex/access.html)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00457/001_reindex/verified.json)

**The same G5 reader could recover 1,476 original passages when
given their address, but found just one using the old learned
keys.** Refreshing the keys from unchanged roots recovered 425.
A separate index of the subwords present when each passage
was written recovered 913. All four counts are out of 1,536
questions. These are the primary Bookends results after six
writing dates.

That independent lexical index also kept **99.40% to 99.93%**
of the prediction benefit of using the same index with the
literal original text. The cost matters. Its lists of subword
occurrences took 117.57 bytes per record. A literal copy of all
64 subwords can fit in 112 bytes. This establishes a way to keep
access stable. It leaves the storage problem open.

## Why the old records disappeared

Two effects show up in the oldest archive, G0. Even with every
record from G0, the G5 query found the target in the top eight
only 117 times. Mixing six writing dates in one bank reduced
that to **one**. Across 9,216 searches with equally many targets
from each date, just two winning records came from G0. In order
from G0 to G5 the counts were 2, 1,465, 1,878, 1,868, 2,053 and
1,950. The imbalance was much smaller between the other dates.

Rebuilding keys from the decoded text increased exact G0
selection by **27.60 percentage points** with a paired 95%
interval of +25.46 to +29.82. Top-eight coverage was 0.13 points
below a bank written entirely at G5, interval −0.39 to +0.13.
Both cleared the registered thresholds. On newer dates the old
mixed ranking could actually help. For G4 it put 511 targets in
the top eight versus 445 with all G4 records. A high score on
recent memories can hide a loss on the oldest ones.

With the Bookends reader, whenever a true address reached the
top eight on any of the six methods, the reader selected it.
The main obstacle was getting the address onto the list.
On G0 the stable G2 index saved 0.01053 fewer bits per subword
than Refresh, paired interval −0.01655 to −0.00488. Lexical
saved 0.08800 more, interval +0.07648 to +0.09941. The two
fixed indexes differ in how well they rank a passage in the
first place.

## Can the reader find the original?

Bookends, source present. Each cell counts questions where the
reader selected the correct address and exactly restored all 64
subwords out of 1,536. Direct supplies the correct address.

| Index | G0 | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1476 | 1470 | 1487 | 1488 | 1491 | 1493 |
| Saved | 1 | 312 | 399 | 443 | 494 | 485 |
| Refresh | 425 | 427 | 432 | 434 | 433 | 432 |
| Fixed | 355 | 358 | 361 | 361 | 363 | 362 |
| Lexical | 913 | 908 | 921 | 921 | 919 | 924 |
| Current | 433 | 433 | 433 | 433 | 433 | 433 |
| Literal | 951 | 951 | 951 | 951 | 951 | 951 |

| Index at G0 | One date top eight | Mixed top eight | Displaced | Selected | Exact | High on wrong address |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved | 117 | 1 | 18 | 1 | 1 | 85 |
| Refresh | 447 | 447 | 17 | 447 | 425 | 46 |
| Fixed | 377 | 377 | 18 | 377 | 355 | 46 |
| Lexical | 951 | 951 | 17 | 951 | 913 | 22 |
| Current | 449 | 449 | 17 | 449 | 433 | 47 |
| Literal | 951 | 951 | 17 | 951 | 951 | 22 |

## Can the reader use the past?

Bits saved per future subword on Bookends with the source
present. Negative means a larger loss than the recent 32
subwords alone. Direct and Wrong always use the supplied
passage. All six index rows pay for two predictions.

| Index | G0 | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.28228 | 0.28225 | 0.28259 | 0.28294 | 0.28303 | 0.28308 |
| Wrong | −0.41352 | −0.41310 | −0.41342 | −0.41340 | −0.41343 | −0.41351 |
| Saved | −0.00021 | 0.05293 | 0.06566 | 0.07364 | 0.08346 | 0.08127 |
| Refresh | 0.06965 | 0.06950 | 0.06918 | 0.06996 | 0.06964 | 0.06971 |
| Fixed | 0.05912 | 0.05894 | 0.05923 | 0.05917 | 0.05909 | 0.05913 |
| Lexical | 0.15765 | 0.15748 | 0.15785 | 0.15824 | 0.15831 | 0.15824 |
| Current | 0.06982 | 0.06982 | 0.06982 | 0.06982 | 0.06982 | 0.06982 |
| Literal | 0.15843 | 0.15843 | 0.15843 | 0.15843 | 0.15843 | 0.15843 |

| Date | Lexical savings | Above 90% of Literal | Savings if missing |
| --- | ---: | ---: | ---: |
| G0 | +0.15765 [+0.14659, +0.16862] | +0.01507 [+0.01387, +0.01621] | +0.00095 [−0.00045, +0.00243] |
| G1 | +0.15748 [+0.14636, +0.16841] | +0.01490 [+0.01367, +0.01610] | +0.00104 [−0.00036, +0.00251] |
| G2 | +0.15785 [+0.14680, +0.16876] | +0.01527 [+0.01407, +0.01639] | +0.00110 [−0.00033, +0.00259] |
| G3 | +0.15824 [+0.14710, +0.16917] | +0.01566 [+0.01450, +0.01680] | +0.00112 [−0.00029, +0.00262] |
| G4 | +0.15831 [+0.14713, +0.16928] | +0.01573 [+0.01456, +0.01687] | +0.00096 [−0.00041, +0.00243] |
| G5 | +0.15824 [+0.14711, +0.16918] | +0.01566 [+0.01452, +0.01677] | +0.00096 [−0.00041, +0.00244] |

| Missing | High weight | Hurt | Average excess | Gross harm | Worst excess, bits per question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved | 4.69% | 85.58% | −0.00040 | 0.00428 | 2.00000 |
| Refresh | 4.81% | 86.05% | −0.00054 | 0.00434 | 2.00000 |
| Fixed | 5.25% | 85.18% | −0.00046 | 0.00459 | 2.00000 |
| Lexical | 4.31% | 83.83% | −0.00102 | 0.00408 | 2.00000 |
| Current | 4.88% | 86.20% | −0.00045 | 0.00439 | 2.00000 |
| Literal | 4.30% | 83.79% | −0.00100 | 0.00408 | 2.00000 |

## What if practice changes?

Mean over all six assignments, keeping every question.
Exact is a share of all questions. Savings use bits per subword.

| Practice | Direct exact | Direct saved | Saved exact | Refresh exact | Fixed exact | Lexical exact | Lexical saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bookends | 96.63% | 0.28270 | 23.16% | 28.03% | 23.44% | 59.74% | 0.15796 |
| Rotate | 96.68% | 0.28269 | 23.14% | 27.75% | 23.37% | 59.77% | 0.15798 |
| First | 96.14% | 0.28269 | 22.85% | 27.72% | 23.36% | 59.34% | 0.15804 |
| Latest | 72.94% | 0.27296 | 21.40% | 20.74% | 17.29% | 44.88% | 0.15201 |

## Useful can still mean inaccurate

Latest provides a second warning. The G5 model that had practiced
only the immediately preceding format could read just **4 of
1,536** G0 passages perfectly even when given the address.
Lexical found the original address in 951 top-eight lists,
selected it in 948, and delivered a completely correct copy in
**three**. Yet it saved 0.12542 bits per subword, 79.17% of the
gain from literal text. Correct topic or phrase cues can help
next-word prediction even when verbatim recall has failed. This
test does not determine which cues the model used.

Recent alone cost 2.45972 bits per subword. With the source
missing, most Lexical mixtures hurt slightly. Average net gains
were close to zero and all intervals included zero. Gross harm
counts extra loss with favorable questions zeroed out. The
net excess and gross harm above use bits per subword. The
two-bit bound is for one 32-subword sequence. A wrong selection
that starts at 75% weight is counted separately from all
selections that hurt. A small loss bound does not make a
passage trustworthy.

## Qualification and verification

The following table uses the all-G5 positive control and the lexical
index in every bank. Full messages use 1,024 records, eligibility
and searches use 768 targets each, and the two displaced counts
are Current / Lexical. Required at least 85% exact over all and
eligible records, 10% and 40% top-eight coverage respectively,
displacement below 5%, and direct gains of at least 0.10 over
Recent and 0.20 over Wrong. All eight cells cleared the floors.

| Bank | Current exact reads | Eligible exact | Current top eight | Lexical top eight | Shifted top eight | Direct vs Recent | Direct vs Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bookends 0 | 1000 | 748 | 211 | 465 | 12 / 11 | 0.28589 | 0.69452 |
| Bookends 1 | 994 | 745 | 238 | 486 | 5 / 6 | 0.28026 | 0.69866 |
| Rotate 0 | 996 | 745 | 211 | 465 | 12 / 11 | 0.28585 | 0.69441 |
| Rotate 1 | 995 | 744 | 236 | 486 | 5 / 6 | 0.28018 | 0.69849 |
| First 0 | 994 | 743 | 209 | 465 | 11 / 11 | 0.28589 | 0.69453 |
| First 1 | 991 | 742 | 237 | 486 | 6 / 6 | 0.28015 | 0.69854 |
| Latest 0 | 1002 | 750 | 212 | 465 | 12 / 11 | 0.28597 | 0.69462 |
| Latest 1 | 998 | 747 | 239 | 486 | 4 / 6 | 0.28055 | 0.69886 |

The first preflight stopped at a fingerprint mismatch. The
reference map contained new arrays that did not exist in F437.
Building the map from the original fields restored all original
input hashes. The stopped log is `preflight-map-mismatch.log`.
No threshold or data changed. The rerun reproduced every F437
input, including the original G0 and G1 packet bytes, G2 readout,
query projections, candidate lists, Recent and direct costs.

Additional controls changed alternate query pieces and confirmed
their neighbors stayed unchanged. Perturbing later words left
earlier logits and observed selection intact. Reordered and
isolated requests reproduced cached prices. The preceding
positive path had to pass separately from all old-date tests.
Six CPU tests, a synthetic exercise and all seven setup groups
passed. Both full development suites passed.

The cost cache shares work only when the question and all 64
decoded IDs agree. Across all arms, dates, methods, controls and
banks it priced 181,047 distinct observed histories out of
3,538,944 requested, 31,629 future histories out of 516,096
requested, and 1,536 Recent histories. Setup and audit checks
are additional. Main GPU reservation peaked at 306,184,192 bytes.
Timing is in `resources.json` for the shared 4090.

## Hold the stories fixed while the writer changes

Use [F442](../00442-subword-lifespan/README.md)'s four learning
paths and their six generations on [F437](../00437-subword-backtest/README.md)'s
open test panel. These are 1,536 TinyStories passages. Each has
64 stored subwords, 32 observed subwords immediately following
them, and 32 further subwords to predict. Every method sees the
same observed 32. The true address, date, availability and future
are hidden from routing. There is no training, recalibration or
closed exam access.

There are two banks, each with 768 eligible sources and 256
distractors taken from shorter stories. A query shares no exact
four-subword sequence with its own stored passage and no
16-subword sequence with any stored passage. Shorter lexical
overlap, character names and repeated phrasing remain possible.
Each query runs against its own bank and separately against
the other bank, where its source is missing.

Write all 2,048 passages with each writer before using its saved
keys. Use a single writing date per record within any one mixed
bank. For rotation `r`, passage `i` uses `(i + r) % 6`.
Distractors cycle in ascending address order in each bank.
All six rotations give every question every target age. Keep
the same bank and slot addresses. Each bank has exactly 128
eligible sources of each age. For a missing question the age
refers to the excluded source.

G0 is [F354 Split](../00354-subword-relative/README.md), G1
is [F396 Practice](../00396-subword-stableforecast/README.md),
and G2 is [F411 Pair](../00411-subword-pairpractice/README.md).
After G2 the four paths learned independently on identical text.
First practiced G0, Latest practiced the preceding format,
Bookends practiced both, and Rotate alternated through all
pairs. All queries read with that path's frozen G5 model. Only
Bookends enters the two primary decisions. The other paths are
descriptive controls.

## Which addresses reach the reader?

Scan all 1,024 records and keep eight per question. Resolve ties
by lower bank address. For learned rankings compare the cosine
of the mean projected vectors, four 16-ID parts of a record and
two of a question. Keep FP16 projected vectors and accumulate
means and scores in FP64.

| Index | What is kept at writing time | What changes at G5 |
|---|---|---|
| Saved | Learned key from the original writer and immutable root | Query with G5 |
| Refresh | Immutable root | Decode every root and make new G5 keys, including all errors |
| Fixed | Immutable root and learned key from the same G2 model at every date | Query with frozen G2, then read with G5 |
| Lexical | Immutable root and lists of records containing each original letter-bearing subword | Query these lists, then read with G5 |
| Current | All passages written with G5 | Query and read with G5 |
| Literal | Original 64 IDs and the same lists as Lexical | Supply exact text |

Fixed is a counterfactual deployment. The G2 index did not exist
when G0 first wrote its archive. Deploying it on existing records
requires the original subwords or a one-time migration with
possible read errors. Refresh uses only the old message for that
migration. Lexical requires its side information from writing
time. For each distinct observed ID containing an ASCII letter,
add `ln(1025 / (1 + document count))` to each record containing
it. This score uses no frequency within a record and no ordering.
Current and Literal repeat their same control across rotations.

## Select on the observed 32 and predict the next 32

The frozen [F258 reader](../00258-subword-dense/README.md)
predicts the 32 **observed** subwords after each candidate.
Pick the smallest cumulative cost, breaking ties by earlier rank.
Only the gap in bits to second place sets the initial trust.
Use [F430](../00430-subword-trust/README.md)'s original thresholds.
Above 21.63136 bits on learned lists or 24.38601 bits on lexical
lists, start with 75% weight on the selected candidate. Otherwise
start at 6.25%. Use the full thresholds in the code. An accepted
or high-weight result means the larger prior.

For each **future** subword, mix two predictive distributions.
One sees the observed text alone and one also sees the selected
passage before it. Both see earlier revealed answers. Multiply
each current weight by that view's probability of the true word
*after* scoring it and renormalize. Reset between questions.
This is the Soft rule from
[F436](../00436-subword-backoff/README.md). It can lose at most
two bits per sequence against Recent because the initial Recent
weight is always at least one quarter. This bound says little
about how often a bad candidate hurts.

Direct uses the correct address supplied by the evaluator.
Wrong advances the address by one with wraparound in the same
bank, keeping the writing date fixed. Both always read the
supplied passage. Displaced top-eight coverage also advances
the expected address by one. Current alone uses an all-G5 bank.
The same-date column repeats retrieval with all records of the
same version to separate drift within a date from interference
between dates.

## Two independent decisions

For search, require Refresh to improve exact G0 selection over
Saved by at least ten points with a positive lower endpoint. Its
G0 coverage must also reach within two points of Current,
including the lower endpoint. For usefulness, require Lexical
to save bits with the source, keep at least 90% of Literal's gain
and lose at most 0.005 bits per subword without the source at
every date, including adverse endpoints. Literal must save over
0.10 on the point estimate. A point miss is negative. A bound
miss alone is inconclusive.

Use 5,000 paired percentile bootstrap samples within the two
banks, seed 4571. Each sampled question carries all dates,
methods and availability conditions together. Intervals are
individual 95% intervals conditional on these already studied
questions, indexes and checkpoints. The effective panel has
1,536 questions. Six rotations do not give six independent
replications.

## Storage and work

Each deployment has two banks of 1,024 records. A question
consults one bank. The following storage is for **both banks
at one assignment**. The experiment also keeps each version
for the audit. All rows share the tokenizer and F258 reader.
The learned archive methods also use the current G5 model.

| Method | Passage bytes | Index bytes | Combined bytes |
|---|---:|---:|---:|
| Saved, Refresh, Fixed or Current | 2,097,152 | 2,097,152 | 4,194,304 |
| Lexical | 2,097,152 | 240,790 | 2,337,942 |
| Literal | 262,144 | 240,790 | 502,934 |

A root and four FP16 key projections each use 1,024 bytes per
record. Fixed also requires a frozen G2 tree and key projection,
27,735,552 FP32 parameter bytes. Its full checkpoint file uses
57,471,884 bytes. Keeping just the normalized mean as 128 FP64
values would use the same key bytes. Smaller key precision
would require a new test.

Lexical stores 80,391 distinct record memberships as 16-bit
addresses with two arrays of 10,001 32-bit offsets. This
reveals part of the original vocabulary. It costs 117.57 bytes
per record, close to keeping all 64 literal IDs at 128 bytes.
Packing literal IDs at 14 bits would cost only 112 bytes.
The larger learned messages need a separate justification.

A learned query scores 1,024 keys of width 128. Lexical made
5,088 posting visits per present query and 5,085 per missing
query on average, then also ranked 1,024 scores. Refresh
requires 2,048 full message decodes, 2,048 new encodes and
8,192 part projections to migrate both banks per model update.
The experiment precomputes all six sets before assembling each
rotation. It preserves the original roots throughout.

For one deployed query, read eight passages and evaluate eight
95-position histories to choose a candidate. Soft then pays
for a 127-position history plus the 63-position Recent view.
That is 950 language model positions per query. Recent alone
uses 63. Supplying the address costs 127 without candidate
search. Exact subword storage avoids the message decoder.
These full scans and repeated histories establish quality
only. They do not establish subquadratic runtime.

## Reproduce

Use source `d914a62f`, GPU 1 in PCI order and the frozen archives
for F257, F258, F354, F396, F411, F425, F430, F436, F437 and
F442. See [driver](../dev/subword_reindex.py),
[rankings](../dev/reindex_panel.py), [cache](../dev/reindex_read.py),
[measurements](../dev/reindex_score.py) and [CPU audit](../dev/audit457.py).
The [local archive](/home/user/data/research/llm-fundamentals/exp_00457/001_reindex)
contains immutable packets, keys, readouts, rankings, costs and
decisions. Run from the experiment directory.

```sh
export OUT="$(mktemp -d)"
make test preflight
# Check the setup evidence and lab admission before running
make run verify view
cmp "$OUT/scores.json" "$OUT/verified.json"
```

A new process reproduced the arrays and all scores. The CPU
audit rebuilt the dates, postings, rankings, exact recovery,
choices, cache lookups, paired intervals and both decisions.
It checked the causal probability recursion separately with
the likelihood of the whole sequence.
