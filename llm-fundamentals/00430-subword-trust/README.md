# F430 · Combining two indexes and refusing weak evidence

**Negative on both registered tests.** [Plan](../tasks/00418-subword-trust.md)
· [Checks](../tasks/00418-subword-trust.json)
· [Replay](../dev/subword_trust.py) · [Lists](../dev/trust_panel.py)
· [Scoring](../dev/trust_score.py) · [Tests](../dev/test_subword_trust.py)
· [CPU audit](../dev/audit430.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00430/001_trust/verified.json)

**Refusing weak evidence more than doubled the savings from mixed
retrieval**, from 0.07687 to 0.15710 bits per predicted subword.
That benefit depended on having the earlier passage in memory.
When it was missing the gate still accepted 89 of 2,048 matches.
They cost 0.00685 extra bits per subword across all missing queries,
above the 0.005 allowance. Keeping all eight slots for word overlap
gave similar costs and slightly higher coverage than giving two to
learned keys.

## New stories and four banks

[F425](../00425-subword-indirect/README.md) found that overlapping
words offered a stronger cue than pooled keys on adjacent passages.
The learned index still found some passages missed by the lexical
one. When the frozen reader selected the right passage, the next-best
candidate cost about 55–59 extra bits at the median, against 6–7
when it chose incorrectly. Here we test whether to combine the two
lists and when to refuse a proposed match.

Use open TinyStories material excluding every story touched by
[F417](../00417-subword-vintages/README.md)'s original records or
F425's eligible windows. Choose one window in each sufficiently
long remaining story with seed 4301. Each window has 64 stored IDs,
32 adjacent observed IDs, then 32 future IDs. Disallow any four
consecutive observed IDs shared with its stored source. Exclude
a query if a 16-ID fragment occurs in any eligible source. Of
5,696 candidates, 5,690 survived this last check. Take 4,096 after
shuffling. Other studies may have used this stream.

Make four 1,024-record banks. In each, 512 even rows store 1,024-byte
roots written with F354 Split. The other 512 use F396 Practice.
Keep both writers and F411 Pair frozen. Pair reads each root once.
Freeze the decoded text and the current keys rebuilt from it.
A query sees a single bank with both writing dates. For missing
cases, swap to the partner bank with no true earlier passage.
No target ID, address or availability signal enters retrieval.

## Eight candidates in every list

* **Lexical** sums inverse document frequency over distinct shared
  subword IDs containing an ASCII letter. Weight an ID with ln(1,025
  divided by one plus its document count).
* **Learned** averages independent projected Pair keys for 16-ID
  parts, four for a record and two for the query. Rank by FP64
  cosine. Both routes compare all 1,024 records.
* **Mixed** takes the first six lexical candidates, then the first
  two learned candidates outside those six.
* **Shift** substitutes the preceding question's learned list in
  each bank, wrapping at the start. It spends the same candidate
  slots while breaking the direct link to the latter two suggestions.

Given each decoded candidate, F258 predicts the 32 observed IDs.
Choose the lowest total cost in bits. Lower bank slot breaks index
ties, and earlier rank breaks reader ties.

## A separate calibration bank

Use the first pair of banks only to calibrate refusal. Present
2,048 questions to the partner bank with the source missing.
For each policy, sort the cost gaps between first and second.
Require a gap strictly larger than the 103rd highest. At most 102
of those 2,048 proposals can pass. This uses knowledge of which
calibration banks lack the source. It uses no future prediction
errors, candidate correctness labels or changes to model weights.

Use the remaining pair for evaluation. Each of 2,048 questions runs
twice, with and without its source. Keep the same threshold within
each policy. An accepted proposal puts the 64 decoded IDs before
the 32 observed IDs. A refusal keeps only those 32 observed IDs
as in **Recent**. Score the 32 future subwords, making earlier true
subwords visible after each prediction.

The gap thresholds in bits were 24.38601 for Lexical, 21.63136 for
Learned, 23.18889 for Mixed and 24.89358 for Shift. Each accepted
102 wrong matches in calibration.

## What did the extra suggestions add?

Each row covers the same 2,048 evaluation cases. **Offered** counts
true earlier passages in the eight suggestions. **Chosen** counts
those that won the observed prediction contest. **Right** and
**Wrong** count accepted choices. All costs are bits per predicted
subword, lower is better. **Always** accepts every choice. **Gated**
can refuse. **New** restricts gated cost to the 32,805 target
positions whose ID never appeared in the original 64-ID source.

| Source | List | Offered | Chosen | Right | Wrong | Always | Gated | New |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Present | Lexical | 1,248 | 1,248 | 1,222 | 30 | 2.41128 | 2.32392 | 3.03565 |
| Present | Learned | 482 | 481 | 469 | 71 | 2.58791 | 2.42912 | 3.07828 |
| Present | Mixed | 1,228 | 1,228 | 1,205 | 37 | 2.40774 | 2.32750 | 3.03673 |
| Present | Shift | 1,174 | 1,174 | 1,156 | 39 | 2.43056 | 2.33483 | 3.03982 |
| Missing | Lexical | 0 | 0 | 0 | 78 | 2.70990 | 2.49146 | 3.09967 |
| Missing | Learned | 0 | 0 | 0 | 93 | 2.70264 | 2.49422 | 3.10084 |
| Missing | Mixed | 0 | 0 | 0 | 89 | 2.70573 | 2.49146 | 3.10045 |
| Missing | Shift | 0 | 0 | 0 | 73 | 2.71705 | 2.49104 | 3.09963 |

Recent alone cost 2.48461 overall and 3.09542 on new positions.
Giving the reader the true decoded passage by address cost 2.18925.
Giving it the next passage in that bank with wraparound cost 2.88669.

Learned found 132 true passages Lexical missed. The two slots in
Mixed recovered only 51 of these and displaced 71 lexical hits.
Mixed and Lexical shared 1,177 hits. Using new words as a separate
score also shows a smaller benefit there than on all positions.
The gate helped even the weaker learned list. Its always-use loss
of 0.10330 versus Recent became a saving of 0.05548.

Each date covers 1,024 questions. The missing results use the date
of the excluded source. The two dates used different stories.

| List | Split hits accepted | Practice hits accepted | Present cost Split / Practice | Missing cost Split / Practice |
|---|---:|---:|---:|---:|
| Lexical | 604 | 618 | 2.30648 / 2.34136 | 2.47011 / 2.51282 |
| Learned | 236 | 233 | 2.40947 / 2.44878 | 2.46956 / 2.51889 |
| Mixed | 599 | 606 | 2.31295 / 2.34206 | 2.46988 / 2.51303 |
| Shift | 573 | 583 | 2.31904 / 2.35063 | 2.46817 / 2.51391 |

## Decisions

Each entry is the saving from gated Mixed against the indicated
comparison, in bits per predicted subword. Paired 95% percentile
intervals resample 2,048 stories within bank and date, keeping both
conditions together, with 5,000 draws and seed 4302. They condition
on these banks, models and calibrated thresholds.

| Question | Source | Comparison | Saving | 95% interval |
|---|---|---|---:|---|
| List | Present | Gated Lexical | −0.00358 | −0.00817 to +0.00099 |
| List | Present | Gated Shift | +0.00733 | +0.00393 to +0.01086 |
| List | Missing | Gated Lexical | +0.00001 | −0.00259 to +0.00270 |
| Refusal | Present | Always Mixed | +0.08023 | +0.07239 to +0.08828 |
| Refusal | Missing | Always Mixed | +0.21427 | +0.20399 to +0.22459 |
| Refusal | Present | Recent | +0.15710 | +0.14635 to +0.16779 |
| Refusal | Missing | Recent | −0.00685 | −0.00937 to −0.00461 |

* **List** passed against Shift and met the missing cost limit
  relative to Lexical. The present comparison against Lexical
  missed the required 0.005 gain. Even the upper bound fell short.
* **Refusal** beat always accepting under both conditions and passed
  the 0.010 present gain requirement against Recent. Its missing
  cost exceeded 0.005 at the point estimate. The interval includes
  costs below that limit.

Consider keeping Lexical as the default shortlist here. Test a
stricter calibration or a causal probability mixture with Recent
as in [F392](../00392-subword-donor/README.md). Charge both reads
when mixing. These results concern adjacent passages where even
a short phrase can be informative. They say little about queries
separated by a long gap or a change of topic.

## Costs, qualification and reproduction

Every list prices eight candidates over 95 reader positions each.
An acceptance adds 127 positions, a refusal adds 63. Mixed averaged
861.8 reader positions with the source and 825.8 without, versus
63 for Recent alone. This accounts for the selected path even
though we ran both for scoring. Each component scans its full bank.
Mixed and Shift pay for both scans. Reader positions exclude archive
writes, decoding, rebuilding keys from stored text, query projection
and indexing. On a 4090 the main archive stage took 8.78 seconds,
the comparison 34.41 seconds. These are offline stage timings.

All seven setup groups passed before the comparison. Across the
eight bank and date groups of 512, exact reads reached at least
481 (85% required). Learned and Lexical offered at least 103 and
289 sources respectively (10% and 40% required). Displacing the
addresses yielded at most eight hits (below 5% required). Supplying
the correct address saved at least 0.28076 over Recent and 0.67967
over a wrong passage (0.10 and 0.20 required). Each bank had at
least 16,311 new target positions against the 16,000 minimum.

When developing the independent window check we found vocabulary
entries with a newline and spaces. The audit reconstructs the
stream bytes to locate literal double newlines. Eligibility stayed
unchanged. Six unit tests passed. Altering one half of an observed
query left the other half's independent representation fixed.
Changing current and later targets left the current prediction
fixed. All root bytes and models stayed frozen. A fresh process
matched the arrays and scores. A separate CPU self-review rebuilt
the windows, 24,576 lists, four cutoffs, choices, costs, 39 intervals
and decisions. No model fitting or closed data.

Use source `b314df74`, archives F257, F258, F354, F396, F411, F425
and the [Makefile](Makefile). The 4090 was GPU 1 in PCI bus order.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
