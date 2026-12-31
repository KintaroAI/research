# F575 · Pay for the passage only after a shorter prompt gains ground

[F574](../00574-recsa-warrant/README.md) protected the reader's
predictions with an initial preference for simpler recent memory.
It still paid for the same searches as [F564](../00564-recsa-phase/README.md)
and found no clear passage-specific gain on unedited stories.
Can we defer reading until there is evidence the long local window
is unhelpful?

## Release rules

Use F574's three placements and both unedited texts on the same
512-position clock. Freeze the same model. Keep all exact copy
operations, the two nested local comparisons and the outer .05
prior as they were. The ablated GuardCopy is identical for every
rule. Change only the moments when History can search for an
old passage. On a denied call issue exactly the F564 no-call
forecast for that block and carry its outcome into all relevant
filters. No updating any posterior on the results of skipped reads.

Maintain the cumulative bits saved by adaptive Local over Local512,
starting at zero and including only earlier completed 32-ID blocks
of the current 512-ID stream. In all cases retain the original F564
condition on visible words and the current 128-step window.

* **Original** is F574 Guard without an extra condition.
* **Four**, primary, also requires cumulative savings of at least
  four bits. Do not open at the start. This compares two local
  paths before literal voting to separate short-context evidence
  from a change in vocabulary.
* **Two** requires two bits. **Positive** requires a strictly
  positive saving. **Tail** applies the same four-bit test to
  just the two most recent 32-step blocks (or one if only one is
  available).
* **Pace** permits a call every fourth block, phases 0, 4, 8, 12,
  subject to the original gate. **None** must reproduce GuardCopy.

Record all calls before measuring effect and account for every
eligible block. A skipped lookup saves query comparisons and an
older reader forecast. Index maintenance, local forecasts and
copy votes still cost work. No wall time or complexity claim.

## Tests

Require 80% of the savings of Guard over GuardCopy both on
interrupted endings and after subtracting the analogous savings
on Removed. Require at least a 75% reduction in calls relative
to Original on natural TinyStories. Keep F574's safety gates
against Anchor on Intact and Removed endings (.002 bits per
ID) and both entire natural streams (.00015). Use paired
differences for savings and the margin .25 times Original calls
minus new calls for cost. Test an additional stricter requirement
of 75% fewer calls on the plays separately. Report natural
predictions, gain over Pace, 32-step opportunity costs,
worst token and maximum ending cost.
As in F574 use 5,000 paired draws over triplets and 5,000 circular
draws of 32,768-token blocks over each unedited text. Success
requires all relevant point margins and lower 95% endpoints
nonnegative. Negative if any point misses, inconclusive on
interval-only failure. Report each rule separately.

Before admission require the same prices and vote bindings,
pre-update clock tests, planted changepoints, future and
unread memory perturbations, the empty and original schedule,
joint probability caps and decision fixtures. Require full
agreement with F574 in the final run. Replay from scratch and
independently check calls, branch probabilities, saved work and
all decisions on CPU. The closed exam stays sealed.
