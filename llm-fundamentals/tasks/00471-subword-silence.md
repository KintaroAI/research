# F483 · Can a reader leave an unconvincing memory unused?

[F476](../00476-subword-tagtest/README.md) confirmed the short
Rare8 address, but the reader still gave high weight to wrong
passages on 201 of 3,072 absent-source questions. Even low weights
made many questions a little worse. [F437](../00437-subword-backtest/README.md)
already found a tension between abstention and predicting with two
views. Here preserve causal updating only where there is evidence.

## One calibrated permission

Keep all F476 questions, archives, F258 costs, shortlists,
rankings and 32-token predictions fixed. Run on CPU. Never
reselect passages based on future text. An address has a score
equal to the lead in bits of the best passage over second place
at predicting the 32 **observed** subwords. Test Rare8. Keep
the existing inherited threshold from F476. Separately use a
new threshold from **only F471's missing-source** Bookends
Rare8 searches. Each question has six calendar assignments.
Take the maximum lead per question over assignments. Sort those
1,536 scores descending. Use the sixteenth for a nominal 1%
upper tail and require strict greater-than. Count achieved
fractions on both collections. This is an empirical test,
with no coverage guarantee across changes of distribution.

* **Soft** is F476. Starting weights .75 on acceptance and
  .0625 otherwise. Update from realized token probabilities.
* **Silent** keeps the inherited cutoff and sets the low
  weight to zero. Isolate the cost of skipping a weak forecast.
* **Recalibrated** replaces only the cutoff in Soft.
* **Selective**, primary, applies the new threshold to Silent.
  Never run the continuation with the passage after refusal.
* **Hard** takes only the winning forecast after passing the
  new threshold, otherwise Recent. Isolate the benefit of
  retaining both views when starting at high confidence.
* **Reversed** assigns the same number of permissions within
  each bank and condition as Selective by circularly displacing
  its decisions by 384 places. A broken diagnostic only.

Use teacher forcing as in F476. The adaptive two-view mixture
gives a two-bit worst-case excess bound against Recent over
the full continuation, at any nonzero initial weight in this
test. This is a bound on the loss of a sequence of targets
conditioned on the same history. It cannot hold generated
histories fixed. Use the F436 cost proxy of 760 input positions
for ranking, plus 63 for Recent and 127 for the retrieved
continuation only when actually used. Zero initial mass remains
zero. Count saved scoring positions separately from index work.

## Verdicts

Score only F476. Its earlier aggregates informed this question.
No cutoff is estimated from F476, but this is development
evidence. Use 5,000 paired draws within the four F476 banks,
seed 4831, percentile 95% intervals. Call point misses negative
and insufficient precision alone inconclusive.

* **Transfer** requires at least 90% of Soft's present savings
  and a positive lower bound for that paired difference.
  Require at most 3% high permissions on absent questions,
  including the upper bound, at most 3% harmed on those
  questions (excess above 1e-10 bits per question), at most
  .002 bits per ID mean absent penalty including its upper bound,
  and at most two bits total excess per question in both conditions.
* **Assignment** requires at least .03 bits per subword more
  present savings than Reversed, lower bound above zero, at
  identical continuation cost. Also report losses conditional
  on a wrong high permission in both conditions.
* Separately report how often the source is available among
  eight and the best passage changes if just the first or last
  16 visible-token costs contribute to selection. The latter
  costs condition on previous IDs. This is a diagnostic of
  evidence across a question and uses the full list selected
  from 32 IDs. No changed future forecast for these two cases.

Before admission verify both archives, visible costs and slots,
baseline effects, calibration disjointness, no dependence
on future outcomes, zero-weight and exact threshold behavior,
proper prefix causality, bounds, work, and verdicts. Halt for
any nonfinite values, an unavailable control or changed reference.
Rebuild in a fresh process and independently audit on CPU with
the sequence likelihood ratio. No new training or closed exam.
