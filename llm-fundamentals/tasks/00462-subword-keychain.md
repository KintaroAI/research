# F474 · Can small maps keep six dates searchable?

[F409](../00409-subword-keymap/README.md) aligned one update
using paired key projections from current text. On literal quotes
its centered orthogonal query map lifted top one from 11.58% to
18.69%. Ridge reached 19.48%, a mean shift 15.45% and mapping
every old key forward 20.24%. Fully rebuilding reached 39.38%.
[F457](../00457-subword-reindex/README.md) found a more severe
failure after five changes. In the mixed Bookends archive the
latest learned query offered one of 1,536 oldest records in its
top eight, compared with 447 after rebuilding.

Can we **compose** five adjacent changes of coordinates to
repair this without revisiting the archive? Unlike a direct map,
the chain needs only adjacent writers during calibration. Test
the actual benefit on indirect queries with all dates competing.

## What is allowed into a mapping?

Freeze G0 through G5 from F442's Bookends path and reproduce
F457's saved key and query projections. Pin the F257 training
stream. Use 8,192 clean 16-ID calibration fragments and another
8,192 for checking the maps, the first 16,384 blocks in order.
These are separate from the open report split. The same anchor
texts recur at each update. No query, answer, candidate, archive
payload or search result enters the fit. Count exact 16-ID
matches to query halves and report sensitivity after dropping
those queries from the evaluation. A writer may have seen this
text while training. No parameters of a neural network change.
Keep the closed exam sealed.

Use F409's FP16 projected keys. Fit affine maps in FP64 from
the newer writer into the older writer's coordinates. Center
both anchor sets before fitting and restore the older mean.
For orthogonal use the polar factor from the cross-covariance
SVD, permitting reflections. For ridge penalize with 1% of
the mean diagonal of the centered input Gram matrix. No tuning.
The chained maps use the G5 to G4 transform, then G4 to G3,
and so on. Keep one 129 by 128 FP64 matrix with bias per
boundary per deployed method. Neither refresh nor update
the stored keys. Report the separate cost of knowing the
writing date of each record and storing or generating anchors.

## One mixed bank at a time

Use F457's 1,536 indirect questions. Compare both banks, all
six rotations, true and missing source conditions, the same
G5-decoded payloads and the same observed and future spans of
32 subwords each. Shift addresses by one within each bank as
a damaged control. Use no lexical matching, exact text postings,
labels, source availability or future words in ranking. The
model can still encode short common fragments. Include a
descriptive subgroup of the 585 queries where F457's lexical
top eight missed the target. The subgroup has no effect on
routing or decisions.

Compute a G5 query by averaging its two raw projected halves.
Map that vector to the date of each stored key. Compare with
the mean of the four stored parts using cosine. Use the same
G5 query unchanged for G5 records. Rank all 1,024 candidates
together. Keep eight, resolving ties by lower address. Compare
the following methods at that same budget.

* **ChainOrth** and **ChainRidge** compose the five adjacent
  fits. **Shift** changes means only.
* **WrongOrth** and **WrongRidge** break the anchor pairing.
  Roll target rows by 1,003 times the newer generation index
  modulo 8,192 before each adjacent fit.
* **DirectOrth** and **DirectRidge** fit the corresponding
  G5-to-date map in one step. Count the need to retain the old
  writers or their anchor outputs until G5.
* **Saved, Refresh and Fixed** are F457's original learned
  controls with the identical payloads. Refresh reads every
  old message and re-encodes its text at G5. Fixed uses G2
  on original text at every writing date as well as at query
  time. Neither is a portable map.

Select the candidate with the cheapest F258 prediction of
the observed words. Use F430's frozen learned threshold for
the gap to second place. Use F437 Soft to mix the candidate
and Recent probabilities on future subwords. Keep F457's
identical tie handling, cost caching, both prediction views
and all readings. Report top-eight coverage, one-date coverage,
selection, exact recovery, which dates won, false high weights,
net saved bits, harm frequency, and sizes and costs separately.

## Stop for an invalid setup

Require F457's exact writer and code hashes, all six saved
key arrays and the G5 query array. Reproduce the three learned
reference rankings, choices, exposed costs, next-word outcomes
and all primary reference counts. Check causal prices and exact
cache identities before opening comparisons. Require held-out
G5 anchor self-retrieval above 99% at top one in banks of 1,024,
displaced addresses below 5%, and at least 1,500 report queries
with neither exact half in the fit pool. Test known orthogonal
and mean-only changes on synthetic full-rank vectors and require
near-exact recovery. Test broken pairings, ridge normal
equations, composed versus sequential affine application,
unchanged storage, unit normalization and date assignments.
On real held-out anchor spans report cross-date similarity and
same-span retrieval as diagnostics, allowing weak results.
Treat poor transfer to search as an outcome.

## Decisions

Judge ChainOrth and ChainRidge independently. Use the paired
1,536 questions and 5,000 percentile bootstrap draws within
bank, seed 4741. Keep all rotations and methods together.

* **Repair.** On G0 require recovering at least half the lost
  top-eight coverage between Saved and Refresh. Require beating
  Shift and the corresponding Wrong control. Require positive
  savings over Recent on G0.
* **Balance.** At every date require coverage at least 80% of
  Refresh and at least 80% of its positive present gain. The
  target generalizes F422's 80% recovery goal. Require missing
  mean loss within 0.005 bits per subword of Recent at all dates.

Require adverse 95% endpoints as well as point estimates.
A point miss is negative. A bound miss alone is inconclusive.
Report each test, including negative results. The intervals
describe fixed banks and model paths. No generalization to
new training seeds is claimed. Save inputs, anchor projections,
maps, lists, candidate prices, readouts and decisions. Rerun
in a fresh process and independently audit maps, ranks, prices,
intervals and verdicts on CPU. Allow 25 minutes per phase and
65 minutes overall.
