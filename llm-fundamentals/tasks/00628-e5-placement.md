# F640 · Does the graph depend on where a memory was inserted?

[F639](../00639-e5-cap/README.md) built and read a similarity graph
with hard limits. It retained 545 of 580 old hits on the original
stream. [F632](../00632-e5-dual/README.md) showed how a tree's apparent
advantage disappeared when we placed the targets elsewhere. Change
only arrival order. No retraining, search tuning or closed exam.

## Design

Use F624's 131,072 original records and 934 endpoint questions. The old
638 questions have 580 exact hits. Keep newer, two-, three- and
four-record groups separate. Restore F639's original endpoint and
rebuild both graphs from scratch on each of three F632 orders. Last
rotates the first 1,024 to the end, Shuffle scatters the records
with seed 632, Half rotates the scatter by 65,536. The latter two
are related, not independent seeds. All graph seeds stay 624.
Independent builds may run concurrently, with each processing its
entire stream serially. Only query when all 131,072 are present.

Keep H32, Cut, Same and Bound exactly as in F639. Same uses bounded
traversal on H32's graph. Bound changes construction too. Return four
original passage IDs and require all support. Map graph rankings
from arrival positions to canonical labels, keeping F632 tree rankings
in their already canonical format. Report Flat, WideTime, WideNear
and Dual alongside, preserving their different budgets. No ensemble
across placements can serve answers.

## Admission and replay

Pin F624, F631, F632 and F639 inputs and source results. Independently
recompute 934 flat rankings including boundary ties and reject changes
to the exact top four. Verify reversible permutations and their archived
hashes, correct positive and missing-member outcomes in every group,
a damaged ID control and stock and bounded real retrieval on an early
prefix with displaced targets. On 192 unique sources require at least
80% correct and at most 5% with displaced targets. Require that using
the wrong address interpretation after scattering yields at most 5%
of exact old hits on every changed order. Retest actual instrumented
calls and boundary conditions. Reject even one charge overflow,
unexplained graph edge, changed control or hidden full scan.

For every new placement, log each insert and query call count, save
and reload both graphs and check the score traces, stored link distances
and reference traversal. Independently recompute outcomes, identities
and the decision. Preserve old source groups when drawing 20,000 paired
bootstrap samples with seed 640.

## Decision

Require Bound to retain **at least 522 of the 580 exact old successes
on every order**. Charge all writes and only the 934 endpoint reads
per order. Each must use fewer than 122,421,248 similarity evaluations
for Bound, the exact scan's bill. This is a shorter read schedule than
F639. Report how many exact successes survive all four orders separately,
regardless of the per-order verdict. Describe reversals, genuine hits
outside Flat, newer coverage and linked evidence. Record throughput only
as a diagnostic. One CPU study with a 60-minute limit.
