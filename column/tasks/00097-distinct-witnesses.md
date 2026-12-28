# C106 · Do four different histories make a second derivation credible?

**Plan · 28 December 2026** · [Experiment](../00106-distinct-witnesses/README.md) · [C102](../00102-rival-messages/README.md)

C102 used two ways to produce each proposed message, restored
the old answer and declined ambiguous assignments. At 32 walk
scenes it still admitted 53 wrong connections. After scoring,
only the 819 right ones had disjoint derivations on four
distinct histories per bit. A second physical wire can repeat
the same information. Can this check safely remove those
mistakes? Does it improve predictions or just accept fewer
connections? Can we commit as soon as the check passes?

## One new condition

Keep C102's 48 frozen pairs of C86 circuits, including 13
without the desired pair. Use the same two old operations,
their own two answers and the eight shuffled wires. Four wires
supply their rival's messages. Origins, addresses, signs, raw
inputs, alternative tasks, rival answer, switch or flip indices
and feedback are unavailable during search. Run the same
generator with two fresh groups, A trials 48–79 and B trials
80–111 on all six layouts. Use the first 64 scenes. One-bit
walks are primary. Redraws of all 24 inputs test the limit of
the variation argument separately. Check the old 32-scene
observations against C102 as a reconstruction only.

Call each operation on all 28 pairs. Keep C102's 784 assignments
and flags for agreement and disagreement, using the same
shuffled order. Keep two additional flags for each pair of
incoming wires. At every eighth scene up to 64, compute the
following choices from the prefix alone.

- **Both** needs two distinct, novel proposals. Each must have
  another derivation by the opposite operation on disjoint
  wires. Together the proposals must reproduce the old answer
  through the first operation. Compare up to fixed complements.
- **Unique** adds Both's first choice only when every surviving
  pair agrees up to complements and exchange. These are C102's
  two unmodified controls.
- **Four** starts with Unique's choice. For each proposed bit,
  at least one disjoint derivation must use, together with
  its original derivation, four histories that are pairwise
  different up to sign. Every two of the four wires must have
  agreed and differed at least once. Otherwise withhold the
  connection. Never fall through to another assignment.

Keep all other signals and access fixed. Charge all matched
methods for all comparisons and the full search at each
decision, including the new check. Show how much Unique alone
could save. Run every observation window separately offline.
A stopped reader in the timing test gets no later evidence.

## Fixed timing and spending the same calls

At **32 scenes**, compare Unique and Four on the same
histories. Also average a blind withholding control that
retains exactly as many of Unique's additions as Four within
each layout, scene type and group. Uniformly sample a subset
of those additions. Compute its expectation exactly, using only
opening counts and choices. This tests the value of selecting
which additions to keep. Include Both as a less restrictive
baseline. Record fixed choices at 64 for the longer comparison.

**First** commits permanently at the first checkpoint where
Unique accepts. **Wait** does the same with Four. At 64 an
unresolved reader keeps just the original routes. Charge for
every scene until commitment or the deadline, even when
neither family has the desired pair. Compare Wait with two
offline controls at exactly the same total observation and
decision budget. Each uses Four at its assigned final check.

- **Clock** gives a reader the stop times of that same reader
  on other streams of its layout, scene type and group. Average
  all 31 nonzero cyclic shifts among the 32 streams. This
  preserves the full distribution of waits and reader identity.
- **Pace** spreads Wait's total evenly across all readers within
  the scene type and group. Use adjacent eight-scene checkpoints,
  uniformly assigning the exact number of longer waits. Average
  this allocation exactly. This also tests the cost of waiting
  for the full deadline on permanently unresolved readers.

These benchmarks use no labels. They depend on aggregate or
other-stream stop times and are comparison devices. Wait
depends only on its own input history.

## Teaching and costs

Freeze wiring before any task feedback. Reuse C102's 24
nonlinear tasks, 12,870 subsets, eight practice reports per
subset, rival draws and all sixteen rival settings on held
rows. Train the four-entry tables after predicting, from
a single correctness bit. Prefer the least conflicted table,
then Demand, Shuffled, extra as before. Hold old circuits
fixed. Measure exact intended pairs on all 256 raw settings
up to exchange and sign, held and live error, use, sensitivity
to the rival, fixes and losses. Reference no addition and the
supplied C91 wiring. Recompute all used voting problems
and match the pinned C102 totals.

For matched readout costs, evaluate the third table even when
no connection is accepted. In those cases both operations
take shuffled wires 0 and 1, with the extra table ineligible
to serve. It still receives the same reports. Check equivalence
to no addition. Show costs with and without this unused work.
Account for actual observations and absolute calls. Separately
price assignment checks, state, failed searches and time before
teaching. The search in this test has no live task labels
to forgo. No label, hidden eligibility bit or target placement
controls commitment.

## Decisions before data

Require both fresh walk groups separately and complete old
retention. Require a genuine test of the safety claim at 32.
Unique must make at least one wrong addition. Four must prevent
all wrong additions, keep every correct one and recover more
than blind withholding at the same count. Otherwise report a
miss, or no test of repair where Unique makes no mistakes.
Also require held and live error each within +0.25 percentage
point of both Unique and Both. This bound allows C102's
0.15-point cost of removing some useful unintended signals.
Report any increase. Credit a predictive gain over Unique only
with at least 0.25 point lower held error and no higher live
error. Evaluate C102's 90% coverage and one-point gap to supplied
wiring separately.

For early commitment, require Wait to retain all of First's
correct choices in the same reader streams, make fewer wrong
additions and none itself, recover at least 90% of available
pairs, and stay within one held point of supplied wiring.
Require at least 20% fewer observation calls than a fixed 64,
at least one point lower held error than both Clock and Pace,
and live and held errors each within +0.25 point of Both and
Unique at 64. Report every criterion even on failure.
Apply the same checks to independent scenes as a diagnostic.
Do not pool groups to rescue a miss.

Use CPU only. Precommit, test before and after, verify
histories, budgets, feedback and decisions independently,
repeat, compare exact results and test a standalone viewer.
Stop on leakage, mismatched references, irreproducibility
or changed original circuits. No tuning or closed exam.
