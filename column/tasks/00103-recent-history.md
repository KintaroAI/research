# 00103 · How much raw history must survive a delayed request?

**28 December 2026** · [C112](../00112-recent-history/README.md) · [C111](../00111-request-input/README.md)

C111 paid up to 612 bits per task to retain raw observations
until a contradiction. How small can a fixed buffer be and
still recover the benefit? A late switch may need recent
observations. If any equal number works, a record of the
first observations would need fewer writes.

## Hold the trigger and the budget fixed

Pin both C111 archives. Reuse the earlier, later and fresh
C111 groups separately. All have been studied. Keep the
original 36 guesses and correctness reports up to the switch,
the exact time of each request, wire order, candidate
priorities, offer pool, test split and frozen networks. Refit
only the 228 requesting tasks. Carry over every untriggered
outcome from C111 by identity, including missed contradictions.
Check both zero and full history against C111 controls.

On every task store up to k paid observations before switching.
Try **all integer capacities from 0 to 36**. Recent overwrites
the oldest observation when full. First retains the first k.
Each record costs 16 bits at the sources and one recovered
answer bit at the reader. Charge writes across all tasks,
including those that never switch. On request replay only
those records into empty Scratch counters. Never reveal
discarded patterns, target identities or future answers.
Predict before feedback and update once per new report.

Compare on the remaining C111 questions in three ways.

1. **Fixed**, primary. Use the exact C111 Request offers in
   the original order, revealing one row choice per round.
   These choices came from a full-history teacher. This
   isolates replay at matched questions but the teacher
   could indirectly convey discarded information.
2. **Empty teacher.** Fix the choices to the same C111 Fresh
   sequence for all capacities. Its questioner used no past
   raw history. Both fixed controls replay only row indices,
   never the teacher's predictions or reports.
3. **Adaptive.** Let the actual replacement reader ask by
   C110 Split after each update from its own retained history.
   This is the test of stand-alone memory savings. Use the
   same remaining label count and C111 tie priorities.

## Predeclared measures

Score exact functions on all 256 assignments, errors on the
same 192 held rows, errors on patterns absent through the full
offer, live mistakes and gain or loss against Stay and full
Request. Report requested tasks separately. Describe variation
by affected layout and how much evidence is missing where
no request fires.

For each buffer and question policy give the smallest capacity
such that **it and every larger capacity** recover at least
90% of C111 Request's improvements over Stay on both exact
functions and held errors in **each of the three groups**.
Report an exacting threshold separately, retaining every
C111 exact task with no higher held error total in any group.
Use C111 Request as the reference even for the empty teacher.
If no capacity qualifies, say so. Count gains and losses,
show unsmoothed curves and check deleting one affected layout.
Favor either storage rule only if its 90% threshold is
strictly smaller for both Fixed and Adaptive. No claims of
generalization beyond these layouts. Count hidden history,
transmissions, questioner costs and dependence on replay.

CPU only, one or two workers. Stop for leakage, changed
requests, failure to reproduce the applicable controls,
unmatched question or label budgets, disagreement with
separate reconstruction or repeat mismatch. No tuning.
