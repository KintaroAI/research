# F204 · Can a frozen reader choose which old detail to reopen?

**29 December 2026** · [Crossed histories](../00200-summary-history/README.md)
· [Recursive compression](../00198-summary-recursive/README.md)
· [Work budget](../../TREE_RESEARCH.md)

F200 found 94 strict old-name wins with raw memory, zero with the
Ordered root and 92 when given four exact states at a privileged
location. Can attention to decoded estimates identify which exact
states to retrieve before seeing any of the name to be scored?

## Read before answering

Reuse F200's 128 open medium-gap stories, Dense 1461, layer-two split,
cutoff, Ordered codecs and four crossed old and recent histories. Freeze
all weights. No training or selection on this set. Keep the exam sealed.

Compute the stored roots and the recent prompt states with all bytes
from the start of the second mention onward erased. Check agreement
with the normal causal pass. Decode just the roots. The selector sees
only two tensors per intervention, old estimates and exact recent prompt
states, plus the frozen reader. It receives no raw old keys, names,
token IDs, story metadata, marked locations or candidate suffix.
The fixed decision time at the end of the prompt is given. As in F200,
recent states already incorporate the effect of the original old prefix.

For each crossing separately compute attention from the last 17 prompt
positions to all allowed positions including the recent prompt. Use the
reader's normalized Q and K, the usual scale, the causal mask and a
separate softmax per head. Retain the probabilities on the estimated
old states. For layer four first run a provisional dense third layer
on those estimates and the recent prompt.

* **Rise** sums positive increases from the mean of the previous
  16 queries to the final query, separately rectified at each old
  position and each of the eight heads across layers three and four.
* **Third** uses only layer three for the same rule.
* **Mass** sums the final query's probability across all eight heads.
  **Past** sums the preceding 16-query means, a stale-query control.

Sum the signal over candidate spans. Choose the largest sum, breaking
ties at the earliest span. Two exact-state budgets apply independently.

* **4** is primary. All contiguous four-position spans are eligible.
* **64** is a secondary diagnostic. Choose one complete aligned
  64-position page. Report if a name crosses a page boundary.

Use **Early**, **Last** and **Random** for both budgets. These choose
the first, last or uniformly sampled legal span. The random draw uses
seed 204, shared across the four crossings for a story and independent
of the name. Unlike F200's damaged control this can hit by chance.
Only **Oracle** sees the first location and opens a four-state span
beginning there or the page containing its first byte. Keep **Raw**
and **Ordered** as reference points without selection.

Commit the address before opening any exact old states. Patch only
that span in place. Reuse the same address for both candidate strings
and every byte of each candidate. Rerun both upper layers. Score
complete names as in F200 and report strict wins for the old source
across all four interventions. Also report matched, swapped and
strict recent wins, signed influences in bits, and how often the
chosen span contained every byte of the first name per intervention
and in all four. Report strict wins when the full span was missed
in at least one crossing. Opening the right page alone cannot certify
that the reader used it.

## Admission and independent checks

Use the 3090. Stop on failed admission, nonfinite output or eight
minutes per command. Pin F200, its inputs and its three control
score archives. Reproduce all crossed Raw, Ordered and Oracle4
scores within 0.000001 bits, including strict counts 94, 0 and 92.
Require agreement of pre-answer states within 0.00001 after suffix
erasure. Verify both budget selectors on artificial signals where
the rising and stale locations differ and a tie is present. Test
the actual query probabilities on the first two prompts against
separately normalized FP64 attention over each allowed key prefix
within 0.00001. After admission verify a second crossed join,
independently sum complete-name probabilities and recompute
addresses from the saved per-head probability summaries.

## Decision

Compare Rise4 to Early4, Last4, Random4 and Past4, pairing whole
stories. Use 5,000 shared bootstrap draws, seed 204. Require a
positive lower 95% limit on the mean strict-win difference against
each control and at least 80% of Oracle4's strict wins and median
old influence. Passing both retention gates with uncertain comparative
gains is inconclusive. Missing either retention gate is negative.
Report gains even if partial. Show the same contrasts for 64 and
the Mass and Third alternatives as exploratory follow-ups only.
This is one reader and a reused development fixture.

## Work and memory

Count all retained exact states in the archive even when none are
opened. Separately charge roots read, actual FP32 detail read and
one two-byte address per selection. Compare policies at matched
slot counts within a budget. Record reconstructed positions, spans
ranked, projection work and attention work per prompt, plus the
shared lower and final dense passes and the actual batched protocol.
Account for the CPU transfer of reduced attention signals. The four
query policies share intermediate results during measurement. Report
standalone costs for each, including computation of the provisional
third layer when used. No speed or cache saving follows from an
access reduction alone.

With a fixed number of queries, scanning all restored keys costs
linear work per request even in Third. Repeating it at every arrival
is quadratic in stream length. Rise, Past and Mass additionally
require a dense provisional layer. The final reader is dense in
all cases. These implementations fail the routine O(n log n) budget
by construction. This experiment tests whether a useful retrieval
signal exists before trying a more scalable index.
