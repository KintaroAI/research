# F401 · Does updating the weights of two predictions help?

[F395](../00395-subword-streammix/README.md) showed an advantage
for Soft over Hard at three unannounced distances. Soft changed
three things together. Both views remained available, the initial
weights were different and later observations revised those
weights. Isolate the last change.

## Matched predictions and weights

Reuse only F395's verified open likelihoods. Hold fixed the
[F389](../00389-subword-streambank/README.md) rolling schedules,
six writing waves per rotation, paired banks, queries, winners,
refusals and all 32 per-target costs. Report both **Tree** from
Two and **Rare** from Rare2. No training, threshold search,
fresh inference, generated continuations or closed exam data.

For each of 3,840 stories keep its present and missing trials at
each gap (0, 32, 96). No source label, hidden distance or trial
position controls the prediction. Use each search's own frozen
acceptance decision. Let p be the initial weight of the winning
passage. Give the remaining probability weight to the recent
text alone, Suffix.

| Starting rule | p if accepted | p if declined | Views used |
|---|---:|---:|---|
| Calibrated | 0.75 | 0.0625 | Both on every trial |
| Equal | 0.50 | 0.50 | Both on every trial |
| Accepted | 0.50 | 0 | Both if accepted, otherwise Suffix |

The **Calibrated** name refers to using the calibrated decision
to set F395's fixed initial weights. Neither weight is fitted.
Compare two policies within each row. **Fixed** mixes the two
predicted probabilities with that same initial weight on every
subword. **Update** starts at the identical weight and after each
true answer multiplies both weights by their view's likelihood
and renormalizes before the next prediction. Reset the weights
before every question. Price only the target ID just revealed,
never applying it to its own prediction.

This is six policies on each of two searches. The Accepted
diagnostic reproduces [F391](../00391-subword-hedge/README.md)'s
Half and Update at a lower logical cost. It measures the price
of ignoring declined winners with both approaches.

## Check before admission

Pin the F395 source, reader identity and result arrays to F389.
Verify all paired roles, raw winners and thresholds and the
23,040 observed Suffix and winner sequences per search.
Reproduce F395's Half and Soft costs and weights exactly.
Independently check the first prediction for every pair,
unchanged earlier weights under future perturbation, agreement
for identical views, probability normalization, rejection masks,
per-trial resets and sequence probability bounds for Update.
Check matched reader budgets and exercise point and interval
boundaries. Stop on setup failure, mismatch, nonfinite values
or a stage over 15 minutes.

## Decision

The **primary test** is Tree Calibrated Update versus Tree
Calibrated Fixed. For each gap require positive mean savings
over Fixed in bits per new subword and positive lower paired
95% bounds with the source present and with it missing. Require
all six comparisons for success. A nonpositive point is negative.
An interval miss alone is inconclusive.

Report the same paired gains at Equal, at Accepted and on Rare.
Show each method's absolute savings over Suffix. Also compare
Calibrated versus Equal for both Fixed and Update and the cost
of moving from Calibrated Update to Accepted Update. Report
contributions from accepted and declined trials, first versus
last 16 targets, total worst-case excess bits relative to
Suffix, and logical reader positions. Charge the common 920
for query pricing and reference, 191 when the winning passage
is used and 127 when Suffix is used. Other than Accepted's
declines, all these methods pay for both views on all trials.

Use 5,000 paired bootstrap draws by story with seed 4011. Each
draw keeps the three gaps, both banks and all methods together
with fixed assignments. Keep gaps separate. Other comparisons
are descriptive. These stories and some policies have been
studied before. Reproduce every result and independently
recount costs, predictive weights from cumulative likelihoods,
positions, contrasts and intervals on CPU.
