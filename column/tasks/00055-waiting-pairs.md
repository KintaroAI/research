# 00055 · Should the longest-waiting pair get the next check?

**28 December 2026** · [C64](../00064-waiting-pairs/README.md) · [C63](../00063-noisy-practice/README.md)

C63's three late failures all displaced an exact original AND after
two close corrupt reports. The former leader then received no check in
83, 85 or 136 remaining scenes. Does giving the challenger turn to the
pair that has waited longest restore correct leaders and save predictions?
A recheck could also reinforce bad copies or delay useful competitors.

## One change

Repeat the two C63 practice histories. Through scene 128 use identical
training and wiring. From 129 through 640 keep the same leader priority,
ballots and reserve. Check the leader and **one** challenger per receiver.

- **Count** repeats C63 exactly, choosing the nonleader with fewest checks
  over its lifetime.
- **Wait** chooses the nonleader whose last check was longest ago. Start
  the clocks together at wiring, with no change to learned state.
  Refresh both checked candidates after every selection. Lower pair ID
  wins equal waits. Track storage, timestamp writes, messages and CPU.

Apply each schedule to Adjusted, Raw, Fixed and Shuffled (four senders,
six pairs), and to Open and Wide (all 276 pairs). Both rankings are
computed by the five standard methods. Wide again skips sorting and
spends 28 calls through 128. Every arm checks two pairs from 129 onward.

Use the six original seeds 3201, 3202, 6101, 6102, 6301, 6302. Replicate
separately on four fresh seeds **6401, 6402, 6403, 6404**. For each,
repeat visible and hidden rings with clean reports and six flips per
receiver. Each even-indexed source and copy share 25% observation flips
through 128 (Short) or 384 (Long). Preserve all targets computed from
the clean ring. After 384 the copies separate and both streams are
reliable. The learner receives only the observed bits and, after each
prediction, its own correctness bit. No masks, source identities, switch
cues, scores from probes or uncharged checks.

## Decision before results

Primary comparison is **Wait versus Count for Long Adjusted** with
visible targets. Assess the original and fresh cohorts independently.
To recommend Wait, require fewer pooled errors in **each** cohort
on all four measures and no live reversal for any seed summed over its
two report conditions. The measures are live recovery (385–640), the
subset of live steps with strict votes from both schedules, lifetime
(1–640) and final frozen predictions with independent fair inputs and
separate copies. Ties fail the corresponding pooled gain. Report each
measure even if the conjunction fails. Show seed and feedback differences
and the Short comparison separately. A result confined to the old seeds
cannot establish replication.

Retain C63's full-coverage controls for each duration, cohort and schedule,
including the strict per-setting prediction tests and mechanism checks,
lifetime wins, hidden targets, demotions and majority substitution only
as a diagnostic. Compare frozen probes at 384 and 640. No refusals or
fallback in scored predictions.

Count an exit when an exact original AND leading a live scene loses
the lead to a different pair on update. Count the next check of the
original in either role and time to regain the exact AND lead, including
the final state. Record no return by 640 separately. Wait should recheck
within six scenes whenever six remain on a six-pair list. Report exits,
rechecks, reacquisition and stable endpoint separately. Exit sets need
not match between schedules. A smaller wait alone is insufficient.
If no fresh exits occur, generalization of the recheck mechanism is
unresolved even if overall scores improve.

## Diagnostic on three known C63 histories

For Long Adjusted with flipped reports at (seed, one-based receiver,
last original-led scene) **(3202, 8, 557), (6102, 2, 555), (6302, 5, 504)**,
inspect whether Wait from 129 reaches the same histories. Separately
replay Count exactly through each listed scene. On the next scene
replace its scheduled challenger with the displaced leader **once**,
then resume Count. Also switch to Wait from that point, using the
actual last checks since 128, without resetting any ballots. Compare
with Count on the same remaining examples at the same two checks,
reporting when the original is checked, leads again and stays, subsequent
live errors and final fair errors. These retrospective interventions
use evaluator-selected events. Keep them outside the deployable results.

Stop for any drift in original Count evidence, discovery traces, connections,
examples, feedback, budgets or scoring. Verify independently from raw
votes, reproduce, and stop after this comparison. No tuning or additional
arms. CPU only. Leave the closed exam sealed.
