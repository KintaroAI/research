# F537 · When is an earlier passage worth the work?

[F531](../00531-recsa-stream/README.md)'s learned two-view reader
outperformed Soft, but 1,451 of 1,920 missing-source stories got worse
than Recent. Pricing candidates took roughly half the wall time.
Can we decline expensive and harmful calls **before** paying for them?

## Data and strict timing of information

Train only on [F455](../00455-subword-runfair/README.md)'s 1,396 paired
Catch questions at 64 chunks. These come from [F376](../00376-subword-width/README.md),
also used to fit [F524](../00524-recsa-utility/README.md)'s frozen
reader weights. F455 gives the same 128-subword record format and
completed content ranges as F460 Cap. Keep both instances of a
story together. Derive gains by replaying the exact frozen reader
on those 32 known answers. Neither estimator nor threshold may use
test rows. Use these stories for fitting only.

Test on **F531** at the first eligible snapshot of each of 1,920
paired stories. Report transfer to [F478](../00478-subword-lexbank/README.md)
RareKeys on 3,072 other paired stories with twice as many records
and a different search procedure. Verify disjoint documents between
the fitting and both test populations, including distractors. Reuse
open forecasts. Test sets have been studied before. No closed data.

* Before lookup, only the 96 visible subwords and immutable F370
  rarity and letter tables are available. Summarize lexical diversity,
  rarity, repetition and distribution across the prompt. No bank
  input, hidden gap, encoder call, token prices or future answers.
  A paired query must receive identical permission in both banks.
* After lookup, also allow both raw candidate texts, their similarity
  to the query, rare subword and adjacent pair overlap, and margins.
  Treat the pair symmetrically. Do not include addresses, trial IDs,
  availability, any language model prices or outcomes. Charge full
  search and the cheap comparison even on declines.
* Only accepted queries pay for F531 pricing and the selected
  older read. Every trial computes Recent. Reset mixture weights
  between questions and update only after observing each true answer.
  All language models, feature tables and mixture scorers stay frozen.

## Fit and interventions

Let g be the bits saved on one entire training continuation by F531
Two over Recent. Train a linear score with sigmoid output using
positive weight max(g,0), negative weight max(−g,0) + .25 per row.
Optimize the weighted cross-entropy, divided by total weight, plus
.01 times half the squared slopes. Use an unpenalized intercept,
fit-only standardization and a fixed Newton solver. This rewards
large useful gains while charging for downside and for any call.
The ranking is frozen before evaluation. Use the median fitted
score as cutoff. Break ties by declining. Also report thresholds
at the 25th and 75th percentiles of the training distribution.
These thresholds target a fraction of training calls. Never sort
the test set to decide when to search.

| Method | What earns a call |
|---|---|
| Recent | No calls |
| Always | F531 Two on every question |
| Before | Value score from the question alone |
| After | Value score from the question and two unpriced candidates |
| Cascade | First pass Before's 15th percentile cutoff, then pass a threshold on After fitted for half of all training rows |
| Address | Same post-search inputs and logistic fit, predicting whether either candidate is the correct record |
| Cosine | Larger of the two key cosines, using the same quantile rule |
| Fast | After's same decisions, then approximate 413-position pricing and the frozen learned weights |
| AllFast | Same as Fast with every question accepted |

**After** at the median is primary. Keep Before and After separate
to identify the information that helps. For each selective rule
also evaluate the expected gain when randomly distributing its
same number of calls inside each origin bank, first eligible snapshot
or transfer shard, and availability condition. This evaluator-only
control preserves call counts, including on missing trials. Carry
Fast's approximation through the reader and measure changed choices
and forecast costs against After. AllFast tests drift without
selection. Transfer these diagnostics where the two pricing paths
can be exactly checked.

## Admission, scoring and timing

Stop on leaked information, failed replay, nonfinite values or
incorrect accounting. Require supplied-record savings of .02 bits
per subword on training, positive and negative continuation gains,
both support conditions and known compressed batches. Check that
bypassing the reader leaves the Recent forecast exactly intact.
Test synthetic gates, reversed candidates and call count controls.
Fit once and freeze on both panels, then reproduce fits and forecasts
in a fresh process. Audit independently on CPU. Keep observed
prices physically separate from routing inputs.

Use 5,000 paired percentile bootstrap draws of whole stories within
source bank and first eligible snapshot or transfer shard, seed 5371.
Resample support conditions together. Recompute the matched expectation
within draws. Report first-subword, present, missing and balanced
savings, harm rates and severity, retention, source coverage and
call counts. Balanced means an equal mix of present and missing trials.

Use the F531 timing protocol on the same 512 queries per bank at
full size. Exclude model loading and bank construction. Physically
compact the active rows, run just those searches, price checks and
retrieved reads, and include routing, gathering, padding and transfers.
Record logical positions, padded batches and actual synchronized
wall time on isolated GPU1. Warm all nine policies and rotate
order over nine rounds. Verify timed predictions and decisions
against offline replay. This measures batch throughput.

## Decisions

Compare After with Always on first-eligible F531 trials. Require

* at least 85% of present savings and 80% of balanced savings over
  Recent, with lower 95% bounds on the corresponding differences
  from 75% and 70% of Always above zero
* positive balanced benefit over the matched random allocation with
  a positive lower bound
* at least 50% fewer harmed missing-source stories, with a positive
  lower bound on the reduction, and mean extra cost versus Recent
  when missing below .005 bits per subword including its upper bound
* median paired total time at most 80% of Always.

Report predictive, protection and timing decisions separately.
A point miss is negative. An interval miss alone is inconclusive.
Only a pass on all three establishes practical success. The other
methods, thresholds and transfer are descriptive and cannot replace
the primary result.
