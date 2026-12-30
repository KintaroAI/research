# F447 · Does padding the last batch change the long-gap result?

[F443](../00443-subword-repfold/README.md) tested 1,396 open
stories at a gap of 96. Regroup saved .004742 bits more than
Wide per upcoming subword when the source was available.
Without the source, its advantage had a lower 95% bound
of −.000930, narrowly above −.001. The same query alone
received different scores at the end of each batch. Dropping
39 affected stories lowered that bound to −.001032 but changed
the sample. Keep all 1,396 and isolate batch shape.

## Same controls, one change

Use F443's original verified words, F376 gaps, eligible ordering,
bank membership, 4090 GPU, F370 encoder and F258 reader. No
training, new inputs or closed exam access. Retain all eligible
questions in both banks, one present and one missing outcome per
story. Compare Wide, Fold and Regroup exactly as in F443. Preserve
the same positions and two prices, the same mixture weights and
the same 32 future tokens. Use the existing shorter predictions
only for reference. No recalibration.

Feature encoding uses groups of 512 queries. Reading and pricing
use groups of 32. In **each bank**, append copies of the first 140
questions to the final 1,396 rows. Run all operations on 1,536
queries in full batches. Exclude every artificial row from every
result, taking care to retain all original rows exactly once.
For verification change query order to reverse within each bank,
use copies from the other end of the original list and restore
original order. Check all scores for repeated queries too. No
randomness or new bank layouts. This holds evidence fixed while
changing positions and companions within each full batch.

Report placement, vector, finalist, price, choice, acceptance,
recent, supplied-address and prediction differences from F443
separately for rows before and inside each final partial reader
batch. Inspect any differences before interpreting the result.
The two paired recent forecasts must be identical at every token
and match the same questions at gaps 0 and 32. Supplied earlier
records plus queries must also produce identical scores across
banks. Check exact full-batch replay after reversing the order,
and identical decisions across the previously full first 1,024
queries of each bank. Stop on broken invariants. Count the 140
extra rows in actual comparison and reader costs.

## Fixed prediction and missing-source guards

Repeat F443's longer result as registered. Regroup over Wide
needs a gain of at least .001 bits per new subword with source
present, and a positive lower bound. Its difference in the
fraction reaching a finalist slot must stay at or above
−.01, including the lower bound. A hit still means **either**
of the two finalists is the true one. Require missing savings
over Recent and over Wide to exceed −.001, including lower bounds.
A point miss is negative, an interval miss alone inconclusive.
Fold and changes from the archived results are descriptive.

Use F443's same paired 5,000 whole-story draws in original order
with NumPy default_rng seed 4432. Resample both banks and methods
together with 95% percentile intervals. Measure the contrasts on
exactly the same draws before and after padding. Separately repeat
with 100,000 paired resamples, seed 4471, to gauge sensitivity to
the finite number of bootstrap draws near the missing-source
threshold. Report that sensitivity without changing the registered
decision. No replacing interval methods or thresholds after review.

## Qualification and audit

* Pin F443's original scores, inputs, code, same hardware type,
  model weights and eligible sample. Verify 700 and 696 true
  sources in the two banks and every visible input, with no gap
  leakage. Reproduce eligibility, unpadded query-only forecasts,
  both 20-row mismatches and their 39-story union. Require all
  padded Recent costs to match gap 0 and gap 32 expectations.
* Restore the prior pilot and same-device transfer controls. At
  gap 96 on separate setup stories require the known address
  to save .02 bits over both recent and rotated inputs. Verify
  the first cost after damaging later answers. Validate the
  140 copies, alternate order and zero duplicate weight with
  known examples. Recount F443's saved outcomes and decision
  with its original draw seed. Verify the exact scoring margins.
* Use a fresh process and changed batching order to reproduce
  all retained scores. Audit on CPU the support pairing,
  coverage, tree choices, pricing, mixture, added work,
  differences, bootstrap bounds and verdicts. Stop on failed
  setup, incomplete replay, mismatched checks or timeout.
