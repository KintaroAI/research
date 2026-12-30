# F436 · How much helpful memory survives a safer reading rule?

[F430](../00430-subword-trust/README.md) required a large enough
lead in predicting the observed text before using a stored passage.
This kept 1,222 true lexical hits, yet when the story was missing
it accepted 78 wrong passages. Net harm averaged 0.00686 bits per
subword against a 0.005 limit. Check whether a higher threshold
or blending the reader's two predictions preserves useful gains.

## Keep the retrieved passages fixed

Replay F430's verified predictions on CPU. Use only its Lexical
and Mixed lists, each with eight candidates per query. Each of
2,048 adjacent continuation questions is answered twice, once
in a bank holding the correct passage and once in a bank lacking
it. Each bank holds 1,024 passages written at two dates with
F354 Split and F396 Practice. F411 Pair decoded unchanged roots,
and F258 scored the observed and future subwords. Keep these
banks, candidates, prices and predictions fixed. This is a test
on known open examples. A fresh confirmation would need another
registration. Use no closed data or training.

Take the observed cost gap of the two best candidates. Calculate
each list's cutoffs only on the separate 2,048 missing calibration
stories. Larger gaps signal more confidence. Apply these four
policies on evaluation stories with and without their source.

* **Hard** repeats F430. Use the selected passage if the gap exceeds
  the 103rd highest calibration gap. Otherwise use Recent alone.
* **Strict** only accepts a gap larger than the 21st highest, so
  at most 20 calibration errors pass, about 1% versus 5%.
* **Fixed** uses Hard's decision. Give the selected passage 75%
  weight if accepted and 6.25% otherwise. Reserve the remainder
  for Recent. Keep those weights for all 32 future subwords.
* **Soft** starts with the same weights as Fixed. After predicting
  each subword, multiply each view's weight by the probability it
  assigned to the revealed subword, then normalize. Start over on
  the next query. This repeats the causal rule from
  [F392](../00392-subword-donor/README.md). Fixed holds initial
  weights and cost constant to isolate evidence accumulation.

Price the actual word under the mixture of probabilities.
Both views see earlier true answers. These tests cannot measure
generation from sampled answers. Each trial costs 8 times 95 reader
positions for selection. Add 127 to predict with the winner, 63 for
Recent, both for mixtures even after refusal. Report by condition.
The F430 indexes still cost an extra scan for Mixed. No new timing
claim follows from replay.

## Evidence and decisions

Check F430's verified artifacts, upstream qualification in every
bank and date, story and bank separation, readout, frozen choices
and exact Hard results against F430. Confirm positive benefits of
Hard above 0.10 bits over Recent when present, but net harm above
0.005 bits when missing for both lists. Check gate boundaries, ties,
causal updates on real evidence, resets, mixture normalization,
a closed-form likelihood identity and the Soft loss bound against
Recent. Check cost counting and decision boundaries. Stop before
comparing policies if any prerequisite fails.

Estimate uncertainty with 5,000 paired story bootstrap draws,
resampled in each bank and date, seed 4361. Use two-sided 95%
percentile intervals conditional on these readers, banks and
calibrations. For each alternative to Hard require on **both lists**

1. At least 90% of Hard's present savings over Recent, scoring
   the difference from 0.90 times those savings as in
   [F391](../00391-subword-hedge/README.md).
2. At most 0.005 bits of net missing cost per subword against
   Recent as in F430.
3. A positive reduction in missing cost against Hard.

Require all three even at the adverse interval endpoints. Negative
if a point requirement fails, inconclusive if only the bounds fail.
This tests each policy separately. No search over cutoffs or picking
a winner from the smallest estimated harm. Report Soft against
Fixed directly in each condition to distinguish any benefit of
weight updates. Show the costs and tradeoffs even on a miss.

For each policy also report the share of missing cases hurt, average
positive harm counting improvements as zero, worst loss per complete
question and count with over two bits excess. Show gains for each
writing date and first versus last weight. Net benefit can conceal
harm to specific predictions. Archive weights before each prediction,
costs and gate decisions. Replay in a fresh process and audit with
an independent cumulative likelihood calculation, recounting outcomes,
positions, intervals and decisions. Allow five minutes per stage
and 60 minutes including documentation.
