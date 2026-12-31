# F546 · Check a passage in the same pass that predicts from it

[F542](../00542-recsa-calibration/README.md) found that refusing half
the calls before checking how well a passage fits the visible words
lost important gains. Try to reduce the cost of each check. A
causal reader already builds hidden states for those words as it
predicts the future. Can we read out the costs from those same
states and still retain the forecast benefit?

## Matched experiment

Use [F478](../00478-subword-lexbank/README.md)'s 3,072 paired
TinyStories questions and both 49,152-record RareKeys banks.
Store 128 subwords. Skip 96, observe 96, forecast 32 given the
earlier true subwords. The source is available in one bank only.
The question time is supplied. These are reused open stories.
Reserve F542 for a later replication. Keep the closed exam sealed.

Freeze F258, F370, the [F524](../00524-recsa-utility/README.md)
scorer and [F544](../00544-recsa-pointer/README.md)'s selected Pointer.
Use the same top two passages throughout. Every mixture using F524
has at least .25 on Recent initially. Use its original features,
standardization and scoring on six blocks of 16 visible costs per
passage, with the last 64 Recent prompt costs as the reference.
Each answer updates view weights only for subsequent predictions.
Report per-trial input positions and vocabulary projections
separately. Projection counts include all priced prompt subwords.

| Reader | How it spends work | Positions | Projected subwords |
|---|---|---:|---:|
| Recent | Only the new prompt | 127 | 32 |
| Three | F531 exact separate costs from 64 older subwords, then all three forecasts using complete passages | 1,367 | 352 |
| Two | Exact separate costs, forecast only from Recent and the preferred complete passage | 1,112 | 320 |
| Quick | Three with the 413-position approximate separate pricing in F531 | 1,050 | 352 |
| Shared | Price and predict in one pass per view, both complete 128-subword passages and Recent | 637 | 352 |
| Tail | Shared with only the last 64 older subwords in pricing and prediction | 509 | 352 |
| Cosine | Select the higher cosine before scoring, share one complete passage and Recent | 382 | 224 |
| Pointer | F544 trained token-copy head on the recent hidden state and the two candidate texts | 127 | 32 |

Cosine breaks ties by retrieval order. Keep the same F524 scorer
on the one passage. Zero the comparison to the second candidate
by duplicating the selected features and normalize scores over
only one copy and Recent. Pointer computes the exact target
probability by summing mass at matching slots. Verify against
F544's full-vocabulary replay, including repeated and absent IDs.

The primary comparison is **Shared versus Three**. Also take the
Shared initial weights and exchange the two passage weights while
leaving the candidate predictions intact. Separately use the
Tail weights on the full forecasts. These offline controls test
candidate assignment and the change of prediction context. Report
the effects of visible score drift, changed preferred passages,
first-subword and whole-continuation savings. No tuning or training.

## Qualification and timing

Require a supplied passage to save at least .02 bits per subword.
Reproduce the F524 forecasts with all three views, the exact F531
pricing path, the F537 collapsed forecast and the F544 Pointer.
Rebuild search for the timing sample. Check identical ordering and
causal alignment. Mutating every target may never change scores of
visible subwords or initial weights. Also damage a different suffix
of each row and check the earlier predictions. Alter the earlier
half of the passage. The 64-subword prices must stay unchanged and
the full prices must respond. Fail before main if any check breaks.
Verify actual forward and vocabulary work using counted activations.
Repeat the forecasts in a new process and audit the saved predictions,
weights, timing arithmetic and paired statistics on CPU.

Measure both reader-only and synchronized full wall time on a
dedicated 4090. Sample 64 queries without replacement in each
bank with seed 5461. Use the same rows and 32-example language
model batches, warming every path and rotating the order of
all eight readers for eight rounds. Except for Recent, every
timed call includes a live F370 query, capped postings, reranking,
gathering and similarities. Exclude loading and constructing
the static index. Record the full total and the time from
retrieved inputs through the final forecast on each pass.
Include model and transfer work, normalization and output
projections. Verify timed results against offline replay. Report
median paired ratios and ranges. This measures batched continuation
scoring, with no claim about single-token generation latency.

## Decision

Positive savings are reductions in bits per predicted subword
versus Recent. Average present and missing equally. Use 5,000
paired story bootstrap draws within source shard, seed 5462.
Keep both trials and all forecasts together. Report 95% intervals.

* Require positive savings from Three overall and on present
  trials. Shared must retain at least 95% of both savings, with
  positive lower bounds on the differences from 90%. Require a
  positive balanced advantage over exchanged weights including
  its lower bound.
* Missing-source costs may exceed Three by at most .001 bits
  per subword, with upper bound below .002. Allow at most two
  percentage points more missing trials to become worse than
  Recent. Report harm counts and severity separately.
* Require median paired reader time at most 85% of Three and
  median end-to-end ratio below 1. Report comparisons to Quick
  and Pointer separately. Classify timing from point results only.

A point miss is negative. An interval miss alone is inconclusive.
Secondary policies cannot replace Shared. Evidence from this open
panel will need independent replication before generalization.
