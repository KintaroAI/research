# C97 · Can a reader find useful connections among distracting wires?

**Plan · 28 December 2026** · [Experiment](../00097-distracting-wires/README.md) · [C96](../00096-unfamiliar-messages/README.md) · [C91](../00091-crossed-pairs/README.md)

C96 found all missing message pairs on independent scenes after
32 observations. It was given precisely the four wires that
could help. Test adding two just as variable incoming messages
from the same frozen network. Does reconstructing the old answer
help? Can a second way to produce each proposed bit distinguish
useful bits from coincidentally convincing distractors?

## A counterexample before running

If two old bits are u and v, a distracting bit d can produce
two novel signals u XOR d and v XOR d. Combining these gives
the correct old parity even when d varies independently. A rule
that checks only that answer could accept both new signals.
In the intended construction, each missing signal has a second
derivation on disjoint wires. For example, if the inputs encode
ab, cd, ac and bd parities, then ab combined with ac gives bc,
as does cd combined with bd. Check this without supplying raw
addresses, signs or the operations' meanings. Limited variation
could make false matches appear equally persuasive.

## One change to the candidate pool

Start with C96's 48 frozen C86 reader pairs and their actual
two-input tables. Keep its raw observation streams, independent
scenes and one-bit walks, trials 0–15. Add trials 16–31 by
the same generator. Use all six layouts, 16 streams of each
kind per group, 128 scenes per stream. Exclude the same old
practice and probe vectors. Preserve the relative order of
C96's four messages. Insert the two Demand messages feeding
the opposite reader on the ring, whose four inputs are disjoint
from this reader's inputs, into two uniformly sampled ordered
slots among six. Use a separate seed per stream and reader.
The added messages are genuine frozen outputs, balanced and
independent of the target on the complete input domain. Their
source and addresses are available only to the environment and
auditor. Only the six shuffled bits, two original answers
and access to the two frozen operations reach discovery. No
new labels, wire identities, raw inputs, future rows or replay.

Call both operations on every unordered pair of positions. This
gives 15 candidates on each side. Consider all 225 ways to pick
one per side. Keep two flags per comparison, ever equal and ever
different. Evaluate every criterion for every method. Take the
first qualifying assignment in shuffled lexicographic order or
add nothing. Freeze choices separately after 4, 8, 16, 32, 64
and 128 observations. Decisions may change with more observations.

- **Novel** follows C96. Each candidate must have agreed and
  differed with zero and each of the eight observed signals.
  The two proposed bits must also have agreed and differed.
- **Echo** additionally calls the first old reader on the two
  proposed outputs. Require its answer to equal that reader's
  actual old answer on every scene so far, up to one fixed sign.
- **Twice** requires novelty and a second derivation of each
  bit up to sign by the opposite operation using a wire pair
  disjoint from that bit's own pair. The two chosen pairs may
  overlap. Reuse the cross-operation comparisons.
- **Both** requires all three checks. This is the primary rule.

Also run Novel and Echo only when Both adds a route, and exactly
average a uniform random assignment among 225 at those same
opportunities. These matched controls pay for the same search,
calls and readouts. Show the unconditional choices separately.
Compare Select with no extra route and supplied Cross from C91
as references. Check the old four-wire C96 decisions on the
original streams. Charge search separately, including the extra
operations for validating all assignments, comparisons, state
and transfer costs, even when nothing is accepted.

## What counts as transfer

Freeze the old circuits and the new connections. Repeat C91's
24 functions on every reader and every subset of eight of the
16 relevant raw rows in increasing order. Add independent raw
values for the four opposite inputs at each training example.
Use a shared bank of 12,870 × 8 independent four-bit draws
in Python random.Random('practice-97') order, one getrandbits(4)
per example. Assign the four bits in the two opposite sender
pairs' order. This is one matched nuisance realization for all
tasks and layouts. Pass its actual signed messages through any
selected route. No supplied meanings, task labels before guesses
or test feedback. Recover the answer from one correctness bit
after prediction. Train four-entry vote tables on the two old
routes plus an extra one if present. Predict with the least
conflicting table, old first in ties. Use the C91 fallback.

Score all eight unseen rows with **all four** nuisance message
values apiece. Exhaust the 16 combinations of opposite raw
bits to check that this weighting is exact. Record how often
varying only those inputs changes a frozen prediction. Track
held and live errors, fixes and losses, new route use, missing
partition performance, layouts and false additions where the
old groupings coincide. Exhaustively check equivalence up to
swaps and signs to the intended messages across this enlarged
domain. Verify old retention and reproduce C91's Select and
Cross totals on each task, allowing for the fourfold held count.
Cache only equivalent voting problems. The tasks, networks,
subset bank and observation streams are reused. Do not treat
these counts as independent draws.

## Decision before results

At **32** observations judge independent scenes and walks
separately. Both must pass in the reused and fresh stream groups
separately. Require every old answer intact, no wrong or
unneeded additions, at least 90% recovery, at most one percentage
point more held error than supplied Cross, at least two points
less than each of the three matched controls and a strict gain
over matched uniform on every layout. These thresholds extend
C96's decision to the harder controls. Equal performance with
a simpler rule leaves the need for the extra check open. Report
other windows and whether Echo changes Twice's choice as
diagnostics only. Stop for leakage, failed reproducibility or
a broken reference check. No tuning or closed exam. Precommit,
test before and after, use CPU only, reconstruct independently,
repeat into fresh output and check the offline viewer.
