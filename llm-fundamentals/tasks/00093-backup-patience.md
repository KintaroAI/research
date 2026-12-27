# F105 · Should a saved skill wait for two failed checks before it sleeps?

Proposed before replay on 27 December 2026. [F100](../00100-backup-access/README.md)
lost 0.02809 bits per character during inactive periods after the first vote.
Delaying sleep may reduce these interruptions. It may also exhaust the budget.

## One change

Use the exact F98 and F100 open archives, seed 2701. No updates or new data.
Repeat F100 Check with one or two consecutive failed checks required to sleep.
Each check compares the backup's standalone loss to Never over eight paid
characters every 32. Improvement strictly above 0.03 bits per character wakes
the backup or resets its failed-check count. Otherwise an active backup gets
one failure. Change participation only after the check. Keep F100's split,
merge and switching rules. Carry state including a pending failure over every
boundary, and branch each visit from the same end state. No visit labels or
future losses reach the rule. Charge active and checked targets once each
even when both apply. No budget clipping or offset selection.

## Decision

Reproduce F100 one-failure votes, costs and gaps first. Stop on disagreement.
Use all 12 histories, averaging offsets 0, 8, 16 and 24 equally within a case.
Compare with Always on H stream and each of G, S and H visits after 128 targets.
Adopt two failures only if it improves mean G return loss after the i/o swap
over one failure, **all** four cost gaps are at most 0.03 in **every** case
and stream H uses at most 50% of Always's backup forecasts in **every** case.
The return must be informative as in F100 (Never loses over 0.03 on G for
each i/o case). Invalid controls make the result inconclusive. Stop after this
one comparison. No retuning or new training.

Report offsets, return forecasts, first vote, later interruptions and cumulative
8, 32, 64 and 128 losses. Partition excess G loss before first participation,
while voting and during later silence. Compare the previously measured Clock
as context. These probes reuse passages. Costs measure logical forecasts.
