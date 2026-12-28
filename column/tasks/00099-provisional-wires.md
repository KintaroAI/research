# C108 · Should a reader keep its first explanation for one more block?

**Plan · 28 December 2026** · [Experiment](../00108-provisional-wires/README.md) · [C106](../00106-distinct-witnesses/README.md)

C106 found no wrong commitments on one-bit walks after
requiring four different histories per witness. With independent
redraws, all 88 mistakes came from committing at eight scenes.
A later check could often see the coincidence. Does remembering
what supported that first choice help beyond simply delaying
the decision and choosing again?

## One change to C106

Keep its frozen C86 circuits, eight shuffled wires, two old
answers, operations, stored comparisons and cumulative Four
check every eight scenes. Require both derivations for each
bit, four different histories up to sign, restoration of the
old answer and a unique unordered pair of histories under
C102's Both. Keep C106's first choice and veto order.
Nothing gets labels during discovery. The reader sees neither
input identities nor the rival answer, source of variation,
switch time, conditions, old circuit addresses or task scores.

- **Instant** is C106's Wait. Take the first Four choice
  through scene 64. This also measures committing that same
  choice unchanged after an extra block.
- **Fresh** uses the same trigger. Pay for exactly eight
  more observations and take Four's choice afresh on the
  entire prefix. At this deadline commit once or decline.
- **Confirm** sees exactly what Fresh sees on every reader.
  Keep the initial two wire pairs and the lowest indexed
  qualifying disjoint witness for each. At the same deadline
  require Four still to accept a choice. Also require that
  both stored derivations and the old-answer check preserve
  their original agreements or complements across the entire
  prefix. If they do, commit the initial pair. Otherwise
  withhold even if another assignment now works. Retained
  novelty and distinctness cannot disappear with more rows.
  An old pair passing these tests is still in the unique
  observed class. Do not require identical slot order at the
  later check.
- All three stop without additions at 64 if Four never
  accepts. A trigger at 64 gives Fresh and Confirm through
  72. No retries. Every stop time depends only on that
  reader's observations.

This compares one provisional decision with a fresh decision
at identical deadlines. A fresh replacement may repair an
early error that a veto would discard. Separate these cases.
Measure which stored checks fail, every transition between
right, wrong and withheld and the cost of a refusal.

## Controls

**Minimum** waits at least 16 scenes, taking the first Four
choice at 16, 24, …, 64. C106's early redraw mistakes all
occurred before 16. Also compare a single decision at 16
or 64, no extra route and C91's supplied wiring. All discovery
methods pay for all comparisons and assignment tests through
their deadline. Price the extra storage and checks separately.
The current choice alone is available after commitment.

**Blind** uniformly retains the same number of Fresh openings
as Confirm within each layout, condition and group. Average
exactly, using only release counts. **Same** serves Fresh's
current choice on just Confirm's openings. These two controls
distinguish useful withholding from retaining a better physical
assignment. They use the full matched discovery budget.

## Hidden mixtures and fresh draws

Each stream starts from a uniform 24-bit scene. Draw the
initial duration uniformly from 3 through 15 scenes, including
that first one, before generating observations. In **Settle**
draw new independent scenes until the duration ends, then
flip one uniformly selected bit per transition. In **Scatter**
start with single flips and switch to independent redraws.
The transition can occur on either side of the first decision.
The order with slowing variation, Settle, is primary because
a walk after early coincidences may leave them unchallenged.
Scatter tests the reverse order separately. No restarts,
markers or filters based on future evidence. Exclude raw
C86 training scenes as in C106 by redrawing each rejected
transition from the same source.

Pair the two orders by sharing the initial scene, duration,
wire shuffle and random sources for independent draws and
flips. Use fresh trials 112–175 in A and 176–239 in B on
all six frozen layouts. Derive independent deterministic
streams for initial scene, duration and each transition type
from the layout and trial. No switching decision or deadline
uses this source information.

## Outcome and cost

Score across all 3,072 reader streams per order and group,
2,240 with the missing grouping available. Freeze the wiring
before teaching. Reuse C106's 24 nonlinear tasks, all 12,870
practice subsets of eight, rival draws, correctness reports
and table selection. Train a non-serving extra table on
shuffled wires 0 and 1 on every refusal so every discovery
method pays the same teaching cost. Also price omitting it.
Recompute voting problems and compare every used score to
the pinned C102 archive. Check C86 retention and reconstruct
sample prior C106 histories separately. No closed exam.

Measure exact recovery over all 256 raw settings up to sign
and exchange. Count wrong additions even on unavailable
routes. Report held and live error, held sensitivity to rival
changes, table use, missing-group error, fixes and losses.
Report every deadline and aggregate scenes, proposal and
validation calls, timers, comparisons and storage. The
discovery phase has no labeled practice to forgo.

## Decisions before results

Require both Settle groups separately. A claim of additional
safety needs a challenge, at least one wrong Fresh addition.
With none, label prevention untested in that group. To pass,
Confirm must remove all wrong additions, preserve every stream
that Fresh gets right, and recover more than Blind. Require
at least 90% recovery, held error within one point of supplied
wiring and both live and held error within +0.25 percentage
point of Fresh and Minimum. Require 20% fewer discovery calls
than a fixed 64 and full old retention. These reuse C106's
safety, coverage, cost and error margins. Report any extra
cost against Minimum and any missed improvement.

Credit a predictive gain separately only if Confirm reduces
held error by at least 0.25 point against both Fresh and
Minimum, with no increase in live error. Compare Instant and
Fresh separately to isolate the benefit of delaying. Apply
the same criteria to Scatter as a diagnostic. Do not pool
groups or change deadlines to rescue a miss.

Use four CPU workers. Commit the source before running.
Check independent reconstruction of raw streams, decisions,
score counts, matched access and thresholds. Repeat exactly,
run tests before and after and inspect an offline viewer.
Stop on leakage, changed old answers, failed checks or
irreproducibility.
