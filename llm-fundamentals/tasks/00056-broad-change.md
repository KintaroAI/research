# 00056 · Did many character contexts change together?

**2026-12-27** · [F00069](../00069-broad-change/README.md)

In [F00066](../00066-delayed-check/README.md) the first sustained false
alarm on Shakespeare came largely from a single character pair in
*servingman*. Try a causal input detector that looks for a change across
several different preceding characters. A new text may change many such
contexts even when its average prediction loss is low.

## One comparison

Use the same normalized 27 symbols as [F00063](../00063-longer-comparison/README.md).
Each arriving excerpt supplies 128 transitions between adjacent characters.
Keep a rolling histogram of the last **64 excerpts including this one**
and a reference histogram of **all preceding excerpts excluding the 64**.
No source ID, switch clock, known order, future text, neural model or
raw-text replay. Report alarms after observing the scored row. An alarm
can only affect a subsequent prediction.

For each preceding character compare its two empirical successor
distributions p and q, with counts n and m. Form the equal-mixture
Jensen–Shannon divergence J in base two. Assign that character a
contribution of `4 n m J / (n + m)`, zero if either count is zero.
This weights the comparison by effective sample size. Use zero for
terms with zero probability. These scores are distances, without a
direct interpretation as savings in forecast bits.

- **All** sums all 27 contributions.
- **Broad** drops the four largest contributions on that row and sums
  the other 23. This is the primary rule. A handful of exceptional
  contexts should have less influence on the alarm. Four is fixed in
  advance. A positive score does not require all 23 to change.

Calibrate each rule separately by the same formula. Accumulate counts
through row 512. Measure the largest score over rows 513–1,024 inclusive.
Freeze the threshold at **1.5 times that maximum**. This safety margin
is a heuristic with no formal false-alarm guarantee. The first row
eligible to alarm is **1,025**. Any single later score strictly above
the threshold triggers the first and only alarm. No recalibration or
threshold search. Continue recording for diagnostics. Report the
unmonitored warmup explicitly.

## Ordered gate, then confirmation

Use S for Shakespeare and G for GPT-4 TinyStories. Reuse the F00063
training rows and orders. In each order run both directions and both
same-source controls. No data from the evaluation probes.

1. **Document order.** Require silence through 6,144 rows, then a first
   alarm within 128 new rows in both S → G and G → S. For each negative
   control, relocate rows 3,009–3,136 of the original source to the end,
   preserving their internal order. This gives 6,016 familiar rows and
   128 previously unseen rows from the same source, with two jumps
   inside that source. Require silence throughout all 6,144. Each row
   appears once in a control.
2. **Shuffled confirmation.** Open only if Broad passes all four ordered
   tests. Repeat these four cases for S seeds 2701, 2811 and 2841 with
   the next seed for G. Relocate the same positions in shuffled order.
   Require Broad to pass all twelve. Complete every opened stage,
   including the paired All results, even after a failure.

Report the first crossings, score margins, largest contributing contexts
and false alarms for each rule. Claim an advantage for trimming only
if Broad passes all cases and All fails at least one. If both pass,
prefer the simpler All rule on these tests. A missed, premature or
control alarm fails its rule. Sequences overlap, so report paired
comparisons without treating the rows as independent replications.
A successful detector alone cannot justify allocating new weights.

## Verification

CPU only, up to three threads. Verify the text and order hashes against
F00063 for all opened cases. Check the rolling histogram, clocks,
calibration endpoints, strict threshold, controls and causality on
synthetic inputs. Repeat the complete run and require exact equality.
Independently compute every scored row from cumulative transition
histograms and the entropy identity for J. Require absolute errors
below 1e-7 and identical crossing decisions. Stop on any discrepancy.
Record detector storage, raw scores, an offline interactive viewer,
checksums and unopened tests.
