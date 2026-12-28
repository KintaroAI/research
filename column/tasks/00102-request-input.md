# 00102 · When should a reader ask for raw inputs?

**28 December 2026** · [C111](../00111-request-input/README.md) · [C110](../00110-request-examples/README.md) · [C109](../00109-recombine-detectors/README.md)

C110 found 136 impossible tasks with contradictions after
32 reports and eight more after four questions. Can a local
decision to abandon the frozen messages recover those tasks
without losing the advantage of reuse elsewhere? Test the
value and cost of keeping a history explicitly.

## Cases and access

Repeat the earlier and later C110 groups of 48 layouts
each and add **96 fresh layouts**, seeds 11101–11196.
Construct [C107 Last](../00107-context-bits/README.md)
from scratch on each. Freeze all detectors and original
readouts. Reproduce C109's disjoint, previously unused pairs,
eight nonlinear gates per pair, hidden wire order, random
priorities and 256 distinct ring assignments. Reconstruct
C110's Search and Scratch trajectories on the known tasks.

Use the same announced task boundaries as C110. Guess first,
then receive a single correctness bit. Recover each answer.
Start with 32 practice rows. Offer the next 32 unlabeled.
Choose four distinct rows by C110 Split, asking where the
smaller vote count among all minimum-loss candidates is
largest. Break ties in the same random offer order as C110.
Cumulative candidate loss with fixed random priority chooses
each prediction. Hold out the final 192 rows identically
for every policy.

## Which readers change their input?

- **Stay** uses eight frozen messages and 224 pair and gate
  rules throughout. **Always** gets the eight two-bit raw
  pair patterns instead from the beginning. It fits the
  3,584 Scratch candidates including all detector choices.
  Neither gets target identities or teacher labels.
- **Request** starts as Stay. After report 32 and after
  every further paid answer through 36, check whether every
  candidate has made a mistake. At the first such event
  switch once to raw pairs. Receive the actual raw pair
  patterns from every previously paid row in this task.
  Replay them with the answers already recovered, fitting
  Scratch's cumulative losses and keeping its priority.
  Use raw inputs on remaining offers, omit already purchased
  rows and spend the remaining reports by Split with this
  new reader. If switching at 36, freeze immediately after
  replay. No earlier examples from other tasks or unbought
  answers are available. Charge the buffer for every task,
  including those making no request.
- **Blind** permutes the same switch times, including no
  switch, across the 96 tasks on each layout. Average exactly
  over uniform permutations by evaluating each distinct time
  on each task and weighting by its frequency. This matches
  total labels, replay, raw access, timing and screening work.
  It gives the control the actual distribution for that
  layout. Only Request uses the individual conflict signal.
- **Fresh** switches on the same trigger with empty Scratch
  counters, without any historical raw patterns or replays.
  Its first guess uses the initial priority, including the
  case with no subsequent report.
- **Majority** keeps Stay's practice and uses the majority
  of all recovered answers for deployment after a contradiction,
  falling back to zero on ties. No additional input access.
  Also evaluate immediate freeze after 32 for Stay, Majority
  and Request, including replay where triggered, without
  buying any questions.

## Registered decisions

Primary group is fresh. Require **more exact functions and
fewer held errors** after 36 reports against both Stay and
Blind for credit to the request decision. Apply the same
rule separately against Fresh for replay and against Majority
for switching beyond a simple fallback. Claim a benefit over
Always only on both accuracy measures with lower candidate
work. Any tie is inconclusive. Report both known groups
separately, paired layout wins and losses and effects of
deleting each layout. If there are no contradictions in
a group, mark the trigger comparison there inconclusive.

Credit every exact function on all 256 assignments. Also
count errors among held assignments whose four target raw
bits never occurred in practice or the offer, cumulative
live mistakes, corrections and regressions. Evaluate the
solvable and impossible subsets of Stay, including initial,
late and undetected failures. These are scoring labels only.
Report proposals, replay traffic, storage, work, serving
access and the prior investment. Audit old tables and
forecasts and check Request leaves every untriggered case
unchanged. Compare known paths, selected questions and
scores with pinned C110. No replay claim for policies that
simply keep using their own counters.

CPU only, up to four workers. Stop for any leakage, failed
prefix or frozen checks, unmatched Blind budgets, incorrect
selection, failed independent reconstruction or repeat
mismatch. Keep nulls and failures. No tuning after results.
