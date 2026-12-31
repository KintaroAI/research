# F577 · Confirm value selection with a smaller contribution

[F568](../00568-recsa-headcache/README.md) saved .03111 bits per
subword after interruptions using the largest value per quartet.
It exceeded the intact cost allowance at .00115 [.00087, .00143].
Test a fixed two-thirds contribution of this protected reader,
one third original Age4. By convexity of log loss, F568's upper
endpoint times two thirds is at most .000954. This motivates
a weight. The new panel still has to pass the safety test.

## Other stories, same background

Take all 128 pilot and 2,048 reporting histories of
[F558](../00558-recsa-protected/README.md). These use different
documents and targeted endings from F568 but share placement and
distractors. No closed data. Use all 128 true-history forecasts
in each of Interrupted, Removed and Intact. Recompute the F552
search every subword on the first 15,744 positions using 1,024
fixed centers. Never pass prospective IDs, repeat labels, source
position or availability into the search. Require agreement with
the original four F558 choices on every bank.

Keep F559 Full, F568 Value and the offset-matched Shift. The same
keys appear at the same virtual ages and each replaced old mean
retains eight units of prior. The compact rules reopen their eight
slots per head and layer from real compact caches with the same
short fallback. No change to weights. For all three methods score
raw, protected with F541's .05-bit per-ID limit and a fixed mixture
of two thirds protected with one third original Age4. Score the
full output alphabet. The mixed pointwise limit is
−log₂((1 + 2 × 2^(−.05))/3). Check it on every output.

## Before comparison

Bind the F558 and F568 archives and model code. Check original
story selection, exclusion of F543 documents and suffixes, all
three layouts and at least 2,000 earlier repeats in 800 reporting
stories. Recheck the supplied-address advantage over Wrong and
Age4 on 64 pilot questions, requiring .10 bits against both.
Confirm the literal tree walk, exact original F558 choices for
a pilot bank, compact cache and swapped offsets on actual
states. Change four unseen suffixes per layout and check causal
invariance. For every pilot offset check the three openings
and Age4 against separate calls. Require at most .25 absolute
logit drift, .002 bits mean absolute cost error and 99.5% first
agreement in each layout and method. Check projections, mixtures
and bounds at tolerance 2 × 10⁻¹¹. Stop if unqualified.

## Primary comparisons

Let gain be the Interrupted saving versus unmodified Age4 and
source advantage be gain minus the corresponding Removed saving.

* Require mixed Value to retain at least 80% of both gain and
  source advantage of protected Full. Each paired margin over
  70% of protected Full needs a positive lower bound.
* Require mixed Value to save at least .005 more per interrupted
  ID than equally mixed Shift and at least .005 extra source
  advantage. Both paired lower bounds must be positive.
* Require mean added cost relative to Age4 at most .001 bits
  in each control, including the upper interval endpoint.

Report all three decisions. Point misses are negative and
interval-only misses inconclusive. Show unblended Value,
matched mixed Full and unblended Shift too. Use 5,000 paired
percentile draws of whole story triplets, seed 5771. Count
first choices, harmful stories, worst losses and physical
cache costs. Verify by exact replay in a new process and an
independent CPU audit of placements, sample rankings, scores,
projection, selectors and decisions. No speed or streaming claim.
