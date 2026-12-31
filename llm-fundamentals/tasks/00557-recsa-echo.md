# F569 · Recall what followed a phrase, with permission to ignore it

[F349](../00349-subword-votes/README.md) tested literal suffixes
against a **separate** archive. The best fixed contribution on
the pilot was zero. [F355](../00355-subword-hidden/README.md)
improved the votes with reader states but gained only .000893 bits
per token. Test a different association. Store every observation
in a bounded recent history. Make a conditional guess about the
next ID based on how the current phrase continued last time, and
learn from prior predictions how often to trust that evidence.
This is a small alternative or complement to reading a whole
neighborhood. Keep the neural model frozen.

## Online algorithm

Use the unedited open text and every reported Local512 price
from [F567](../00567-recsa-tape/README.md), in the original order.
Neither stream can see the other. Use separate initial priors at
the reporting start. Warm the rolling index with true preceding
text only. No future targets or probe selection. Never consult
the closed exam.

* At time t store successor positions i from t−H to t−1. Preceding
  IDs needed to compare prefixes can extend 16 earlier. Index by
  the two IDs immediately **before** i. Inspect at most the last 16
  matches to the current pair. Extend the exact comparison backward
  up to 16 IDs. Of these candidates take every one attaining the
  longest match. Vote uniformly over their observed successors.
  With none, issue the base distribution and skip the update.
* Compare H = 16,384 (**Long**) with H = 512 (**Near**) and the
  same long matches using the observed ID at i−17 instead
  (**Broken**). Charge the extra ID of history in Broken. Report
  actual visits, longest length, support, agreement, older contacts,
  and work. Include a 1% fixed contribution as a diagnostic.
* Divide voting events by longest match length, 2, 3, 4–7 or
  8–16. Independently in each group, maintain posterior weights
  over copy fractions 0, 1/1024, 1/128, 1/16, 1/4 and 1/2.
  Give zero a .95 prior and the other options .01 each. Mix
  full distributions with those weights before each prediction.
  Update only after the new word arrives, multiplying by its
  likelihood under each option. No reset within a corpus. Apply
  to the same Local512 prices in all three arms. Report the
  resulting posterior at the end. Each step can lose at most one
  bit. Each entire stream can lose at most −4 log₂(.95) bits
  relative to Local512. This says nothing about positive gains.
* Also test adding Long to the adaptive Local and to History from
  F567. Give each its own independent posterior. Compare the
  combined path with both components as diagnostics only.

## Qualification and decision

Bind F567 costs and input text. Reconstruct exact raw stream IDs.
Verify all positions against a separate causal index, including
supports, caps and ending words. Verify synthetic examples with
a planted phrase, ties, unknown inputs, overlaps, aged candidates,
future changes and table reuse. Require positive savings on the
controlled copy case. Verify the realized price from a sequential
posterior loop against the difference of log marginal likelihoods.
Check both bounds, aperture, timing and decision thresholds.
Recompute in a new process. Use an additional CPU audit of all
prices, statistics and decisions.

On TinyStories require .001 bits per ID saving over Local512
and .0005 over Broken. On Shakespeare require .010 over Local512
and .005 over Broken. Require positive lower endpoints. Separately
require a positive lower bound and .0005 extra over Near on
TinyStories or .005 on Shakespeare to claim benefit from longer
memory on the respective corpus. Use F567 paired circular blocks
of 64 × 512 IDs with identical seeds. As the posterior carries
over, the intervals describe variation in realized performance
under reweighting parts of a fixed sequence. They cannot establish
transfer to other streams. Point misses are negative, interval
misses inconclusive. Report weak base-model performance on the
plays. No training update or claim of semantic recall.
