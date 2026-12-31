# F482 · Did the original writer have a good search geometry?

[F474](../00474-subword-keychain/README.md) moved the query back
to each writer's coordinates. Chained rotations found 274 of
1,536 oldest records in the mixed top eight but only 124 in a
bank entirely from that oldest generation. Rebuilding the keys
found 447. Is the G0 loss mostly a mismatch with G5 or did G0's
original queries already perform poorly? Can changing the metric
of both sides help without decoding all the old records?

## Hold the index fixed

Use the two open 1,024-record banks and 1,536 indirect questions
from F474. A stored passage contains 64 subwords. The next 32
are the entire query. Predict the following 32. Each question
has no four-ID overlap with its own source and no 16-ID match
in any stored source. Use one age per record in six rotations
as in F457, plus six separate deployments containing a whole
bank from just one age. The same question therefore has six
paired writing dates in both designs. Missing uses the other
bank, and a displaced control shifts the desired address by
one with wrap. Neither labels, availability nor future tokens
enter the query. Keep the closed exam sealed. No training.

Reuse the six Bookends checkpoints from [F442](../00442-subword-lifespan/README.md).
Recreate each bank and its projected keys at every writing
date and the corresponding new query projection made by
that exact writer. Keep all stored keys fixed except for the
rebuild control. Use FP16 projected parts and FP64 calculations
thereafter. Average four 16-ID pieces to form each record and
two pieces to form each query. Use cosine after mapping. Rank
the entire bank with lower address first on a tie. Choose only
eight. Exclude text matching and lexical features. The learned
features could nevertheless encode lexical information.

## Compare coordinate and metric changes

Use the fixed 8,192 nonoverlapping 16-ID F257 training fragments
from F474, independently projected by each writer. No archive
passage, query, future or rank score influences the metric.
For date d let m be its anchor mean and C its population
covariance. Use the following three ways to compare a query
and key expressed in d's coordinates.

* Raw uses cosine as in F474.
* Center subtracts m from **both** vectors before cosine.
* White first centers both. Then multiply both by the symmetric
  inverse square root of C plus 1% of the mean diagonal times
  identity. Compute by eigendecomposition, with no tuning. This
  reduces the influence of directions with high variance.

Test Raw, Center and White independently in each family.

* **Native** uses each date's own query encoder. It sees the
  same new observation, never the stored record. This isolates
  ranking without the drift between query encoder and key.
  In a mixed bank it costs all six query encoders and passes.
* **Chain** takes only G5 queries and composes F474's adjacent
  orthogonal maps, restoring the target mean. It includes the
  exact G5 identity. **ChainCenter** and **ChainWhite** are
  the candidates. NativeCenter and NativeWhite check whether
  any benefit would remain without encoder mismatch.
* **Shift** applies F474's translation alone. ShiftCenter and
  ShiftWhite use centered G5 features in the older bases without
  rotating. This isolates the value of learned rotations.

Include F474's wrong-pairing orthogonal map with Center and
White, untouched Saved and complete Refresh using G5 on each
decoded 64-ID sequence. Verify all shared rankings and prices
against F474. Evaluate mixed and single-date banks separately.

## Measure the cost of reading after the search

Use G5 to read the original packets on every main row. Compare
three payloads on the **same NativeRaw all-G0 lists**. First
use these main G5 readings. Also decode with G0 itself to
simulate no change, then separately supply exact stored text as
a perfect-reader control. Keep candidate addresses fixed. Price
the 32 observed words with F258 for each of the eight readings.
Resolve cost ties by earlier rank. Give the winner 75% starting
weight only if its lead exceeds F430's frozen learned cutoff.
Otherwise use 6.25%. Use [F437 Soft](../00437-subword-backtest/README.md)
with Recent as the other predictor and causal updates.

Report retrieval coverage, displaced coverage, exact selection,
exact restored text, savings per future subword, wrong high
weights and missing net and gross harms. Count work to transform
stored keys, serving costs including any old encoders, age labels
and calibration matrices. Report cache reuse separately. No
speed claim. No new label-dependent fit.

## Stop if the comparison is invalid

Before scoring, require all F474 input hashes and setup checks,
the six original key and packet arrays, old rotations, projected
G2 and G5 queries and reference prices. Reproduce mixed and
all-G0 rankings of Saved, ChainRaw, ShiftRaw and Refresh.
Require G5 queried against G5 in NativeRaw to equal F474
Saved on a wholly G5 bank. Each G0 query must use a projection
of the actual observed spans. Test the two halves independently.
Check G0 and G5 full reads of the G0 records as well as literal
copies. Require at least 85% perfect on each bank's eligible
G5 readouts and exact literal reconstruction. Report G0's
unchanged read accuracy whatever it is. Require direct literal
pricing at least 0.10 bits better than Recent and 0.20 better
than the displaced literal in each bank. Test affine invariance
on synthetic rotations with translations. Require centered
matching and regularized whitening to recover corresponding
identical vectors on those controls. Check symmetry, positive
definiteness, identity after regularized covariance whitening,
stable sorting, price causality and every cost cache key.

## Decisions

Resample the 1,536 paired questions within the two banks 5,000
times, seed 4821. Keep rotations, availability, methods and
bank designs paired. Use individual percentile 95% intervals.

* **Origin.** With all G0 records and raw cosine, test whether
  using a native G0 query still leaves more than half the loss
  between Saved and Refresh. Require NativeRaw coverage strictly
  below the midpoint of Saved and Refresh and Refresh above
  Saved. This identifies how much of the empirical gap can be
  attributed to the query mismatch under this ranking rule.
  Do not treat a negative result as proving the reverse.
* **Metric.** Independently require ChainCenter and ChainWhite
  to beat ChainRaw on all-G0 top-eight coverage and savings,
  and to beat their corresponding wrong-pairing control on
  coverage. Quantify the extra gain over changing means alone.
* **Balance.** Independently apply F474's test to each candidate
  in mixed banks. Require at least 80% of Refresh coverage and
  80% of Refresh savings at **every** date. Keep missing mean
  loss within 0.005 bits per subword of Recent on every date.

Point and adverse endpoint must both pass, a point miss is
negative, interval-only miss inconclusive. Save all projections,
metrics, readouts, lists, prices and decisions. Replay in a
fresh process and check independently on CPU. Allow 25 minutes
per phase, 85 minutes total.
