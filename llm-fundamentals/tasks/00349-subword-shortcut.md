# F361 · Predict the search key of a reopened parent

[F356](../00356-subword-carriage/README.md) gave a stronger noun
hierarchy after two expansions of a 64-ID message. Can we get
the benefit while keeping those branches closed? Test place
recognition from single 16-ID excerpts first. Word averages can
cancel irrelevant features.

## One extra projection and a fixed tree

Freeze the [F332 Paired tree](../00332-subword-align/README.md)
and its complete 16-ID search head. Take 131,072 training records,
each 64 consecutive F257 subwords, starting from distinct uniformly
sampled aligned blocks (PCG64 seed 3611). As in F356 save the
512-coordinate FP16 parent. Read it back to four 16-ID messages,
project with the fixed 128-coordinate head and average their FP16 keys
in higher precision. This is a continuous teacher target. No text
labels or category labels. The decoder's copying behavior cannot move.

Initialize an extra head as a copy of the original projection.
Each of the two fits uses the same 4,096 batches of 256 records
(eight complete passes, one new shuffle per pass, seed 3612).
Predict the teacher target by minimizing one minus cosine similarity.
Direct the gradient only to this head. Use the existing AdamW update
and clip, 128 steps of warmup to 0.001 then cosine to 0.0001.
**Shortcut** gets the correct target. **Shuffled** pairs each record
with the next record in its current minibatch. Keep the stored
record and target sets fixed. Also score **Direct** (unchanged head),
**Reopen** (actual target), and **Original** (mean over the four
original children before merging them).

Measure held-out alignment with the actual target on the first 1,024
64-ID validation records. Keep all records at test. If Shortcut
alignment at 1,024 and 2,048 updates is more than 0.05 below Direct
both times, stop as negative. Stop on nonfinite updates or if a frozen
parameter moves. Use the terminal checkpoint, with no model selection.

## Query one piece at a time

Use F348's open report stories after removing pilot groups. Use the
first 64-ID record in each 224-ID window. Divide shuffled arrival
order into eight 1,024-record banks. For each story try each of
its four 16-ID pieces individually. Encode it without a parent or
position. Use the F353 key. Find the parent with the highest cosine
against this query. Do not center on the test set. Measure top one
and ten (stable order by bank index), plus the number of exact ties
for first. Charge the 256-byte FP16 key, 1,024-byte saved parent
and one extra head separately. All lookups here use full scans.
We are measuring the quality of the keys. Report head generation
times separately, excluding model loads and original encoding.

**Primary**. First require Reopen to beat Direct by at least five
percentage points on top-one parent retrieval. If this prerequisite
fails, record a negative opportunity for the shortcut. Otherwise
require Shortcut to cover at least half of that measured difference,
with positive 95% lower bounds over Direct and Shuffled. Use 5,000
paired resamples by story with PCG64 seed 3613. A point miss is
negative, interval-only miss inconclusive. Repeated queries within
one story travel together. These bounds condition on the eight banks.

**Secondary**. Reuse F356's identical 49,152 edits. Require Shortcut
to reach .35 matched noun purity, beat Direct and Shuffled by .05
each, exceed the 99th percentile of 5,000 label permutations and
score 37.5% other-set accuracy. Report the full position and word
group diagnostics and the limits of work per closed parent. These
are pooled word prototypes, with 768 contexts per word.

Verify F356 Paired word measures before fitting. Confirm the packet
order, loss, shuffle, update and stop conditions. Recheck all sources
and checkpoint identities, all 32,768 retrieval decisions per method,
and the two decision rules. Repeat inference and independently recount
on CPU. No closed exam. Allow 90 minutes per stage on the 3090.
