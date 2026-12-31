# F521 · Can the reader decide when to retrieve a name?

[F516](../00516-recsa-transferage/README.md) used eight exact keys
at apparent distance 128. Every question was announced. [F459](../00459-recsa-ordinary/README.md)
used the probability of a name to limit calls with a different reader,
yet still lost .571 bits on ordinary name-like targets. Test the same
trigger on the frozen F516 reader, without an announcement to the policy.

## Comparison

Use F435 DenseLong and F506 Age4 on the open F459 report windows.
Score every one of the final 128 next IDs in 120 disjoint 16,385-ID
windows after the identical observed history. Use the F441 locator and
the F516 content tree with width eight. Build from just the fully visible
remote records at each position. The retrieval branch is a temporary
read of the current prediction. Past predictions always leave the
original Age4 cache intact. No training. One 4090.

Use all 384 open F516 story pairs with both edits and both placements.
Apply the same rule independently per edit. In this probe all positions
are equivalent to independent decisions since no answer is written back.
Evaluate the annotated position only and use the external answer labels.
A gate sees only the ordinary next-ID probabilities. It sees no position,
story label, future, candidate answer set, alternate edit or placement.
The report windows, rather than these sampled questions, estimate the
call rate under continuous use. Exact addresses and full forecasts may
be computed for all positions offline to compare policies.

* **Age4** always declines. **Always** uses the earlier group. **Equal**
  averages both distributions. Fall back when there is no eligible group.
* **Trigger** uses Equal only if the initial probability of the 404 F441
  capitalized IDs is at least .10, the prior F459 threshold.
* **Switch** takes Always on the identical triggers. **Uncertain** uses
  Trigger except when any single token already has probability ≥.5.
  These are diagnostic. Report the expected change from assigning the
  same number of Equal calls uniformly in each report window.

## Qualification before the full run

Hash-bind the F516 and F459 source forecasts, locator, inputs and model.
Reproduce F516 paired wins for both placements and both arms before
interpreting timing. Require all 588 name-like targets and at least
50 missing the same spelling among eligible remote records. Verify
causal tree search against an isolated prefix and unchanged output
under suffix damage. Check the parallel current-token read against
the direct F516 call at three positions. Require the same top token
and ≤.25 logit deviation. Check identical results on a known clue and
a displaced source against the archived outcomes. Stop on control failure.
Test thresholds, probability conservation and scoring before admission.

## Decisions

F459 and F517 motivate the following primary requirements for Trigger.
Require at most 15% ordinary calls, preserve at least 90% of the same
88 distant Always wins and 90% of the 295 intact Age4 wins, plus 90%
of the corresponding both-first sets. The mean increase in bits must
be ≤.002 overall and ≤.05 on the 588 name-like targets. A missed point
limit is negative. If points pass but a paired upper 95% bound exceeds
either bit limit, call it inconclusive. Otherwise pass. Use 5,000 whole
window bootstrap draws with seed 5211. Report hits per edit, both-first
counts, false changes on absent targets and individual harm over two
bits. The name detector is imperfect. The test gives no general
free-generation or online speed claim. Store raw logits, decisions
and search costs, recompute in a new process and audit on CPU.
