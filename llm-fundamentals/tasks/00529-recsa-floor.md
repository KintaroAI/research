# F541 · Limit the price of retrieving the wrong passage

[F534](../00534-recsa-words/README.md) improved the probability of
the next word at known repeat times. Removing the source passed a
mean loss test but 99 of 384 removals cost more than .05 bits each.
Can the reader keep a substantial gain under an individual guarantee?

## One change after retrieval

Freeze the 10,000-ID Age4 distribution A and the distribution R
after opening the Hard locator's first choice. Replay the same
1,056 F534 reporting rows on CPU, with no new modeling, training
or permission fit. Use only A and R, computed from their original
logits in float64. No answer, locator annotation, class, source
availability or other row may influence either forecast. Apply
the following operations before revealing the target.

For each budget b in bits set t = 2^(−b). Require every output
Q to be normalized with Q_i ≥ t A_i for every ID i. Thus the
extra negative log probability for *any* realized ID is bounded
by b, even if the source is wrong. This assumes the same history
and baseline, and does not bound future effects of generation.

* **Floor**, primary. Choose Q_i = max(t A_i, c R_i), with a
  common c chosen separately on each row so Q sums to one. The
  sum is continuous in c and passes one in [0,1]. The solution
  is unique for positive b and strictly positive forecasts.
  It minimizes the KL divergence from Q to R under the constraint.
* **Fixed** takes Q = t A + (1−t) R. This uses the largest
  constant retrieval coefficient safe for arbitrary inputs.
* **Tight** takes Q = A + a(R−A) with a as large as possible
  in [0,1] under the identical bound. Use a = 1 for identical
  distributions and otherwise the smaller of one and
  (1−t)/max_i(1−R_i/A_i). This additional control lets a scalar
  respond to local price changes without fitting a calibrator.
* Report unmodified A and R. Both are available on every row.
  A live implementation needs both to apply the bound.

Primary budget .05. At .01, .02, .10, .25, .50 and 1.00 bits
also describe the tradeoff in savings, first choices and actual
worst losses. No threshold selection or claims of optimality for
next-word probability. Use lowest ID on ties. No closed exam.

## Accounting and controls

Replicate the registered F534 bits and first-choice counts for
both readers in each group. Verify distinct word clusters, target
and row alignment, archive hashes and unchanged lookup. Check a
literal binary case where unmodified retrieval is harmful, an
already-safe case, identity, vocabulary permutation, monotonic
budget slack, batch independence and a tiny independent search.
Check all 10,560,000 ID constraints at every budget and method,
accepting at most 2e−11 absolute numerical error on normalization
or extra bits. Reject nonfinite values and stop on a failed check.
Save per-row outcomes, scales and extrema and repeat in a fresh
process. Use an independent CPU calculation of the projection,
coverage, scores and decisions.

## Decisions

Primary on 384 transfer stories, .05 bits, Floor. Report the 192
familiar repeats separately. Give harm, mean savings, worst
realized loss and count losing more than .05 bits on every panel,
including 384 removals and 96 natural single mentions. Count
correct first choices, losses and recoveries against Age4. Compare
the leading two controls. Report how many IDs hit the floor.

1. **Protection.** Every ID checked at the stated tolerance.
2. **Retention.** Keep at least half the original mean saving on
   transfer, with positive lower bound for Floor savings and no
   negative word-class mean.
3. **Allocation.** Save at least .10 bits more than each of Fixed
   and Tight on transfer, with positive paired lower bounds.

A point miss is negative, uncertainty alone inconclusive. Give
95% paired percentile intervals from 5,000 draws of words within
each class, preserving stories for each sampled word, seed 5411.
Do not pool panels. The guarantee is about log loss for one
decision. First choices may still change and subsequent tokens
may face different histories. These are repeated open questions
with artificial interruptions and supplied question times.
