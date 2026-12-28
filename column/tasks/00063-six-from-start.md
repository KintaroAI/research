# 00063 · Can six pair histories suffice from the first scene?

**28 December 2026** · [C72](../00072-six-from-start/README.md) · [C70](../00070-rule-reset/README.md)

[C69](../00069-supported-pairs/README.md) reached 63 of 64 exact XOR
leaders by 640. After a change C70's Senders reached 59 of 64 by 1,024.
Both kept 276 pair histories per receiver until scene 128. The sender
statistics come from all 24 observed bits and the recovered answer.
The expensive initial pair bank may predict better immediately, yet
contribute little to the first ranking. A correct pair from those first
128 scenes might instead keep useful votes or trigger a later reset.

## Single change

Repeat the eight earlier layouts (6501–2, 6601–2, 6801–2, 6901–2)
and use fresh seeds **7201–7208**. Report separately. Keep C70's
1,024 independent fair scenes, eight receivers and 256 open test
scenes per layout. Static predicts XOR of adjacent senders on a hidden
ring. Changed moves both positions by one at scene 385. Hidden uses
an independent inaccessible ring. No hints, replay or test feedback.
Predict before receiving a correctness bit. All feedback is clean.

Use C70's exact ranking, survivor votes, fresh entrants, alarm and
128-scene revisions through 896. At 128 take the highest four sender
scores. At later revisions reserve a complete consistent leader's
positions. Clear only active sender counts at the first contradiction
of a trusted leader under the Senders rule. Include the current report.

| Method | Initial pairs | Revisions | Alarm response |
|---|---:|---|---|
| Support | 276 | Yes | Log |
| Senders | 276 | Yes | Clear sender evidence |
| Six | 6 | Yes | Log |
| SixReset | 6 | Yes | Clear sender evidence |
| Fixed | 6 | Ignore | Log |

Each six-pair start draws the same four distinct random positions per
receiver using C34's Fixed draw. Allocate **only** those pairs from the
first scene. Remove evicted histories before creating entrants. Fixed
keeps its random list and pays for the same sender evidence and rankings.
Include all 192 sender counters per receiver through 896 in every arm,
including Fixed. All must check two pairs per receiver per scene. Count
ranking calls, support checks, alarm scans, reset writes and CPU time.

## Decision before seeing the new runs

Judge **Six vs Support on Static** and **SixReset vs Senders on
Changed** in both cohorts. Report both additional contrasts as controls.
For each comparison require all of these tests.

1. Require a cap of six simultaneous histories from initialization through
   replacement and no dormant votes or priorities. Count every allocated
   history, resident pair checks and total history time. Require at least
   95% fewer peak histories and 80% fewer sampled peak bytes of learner
   state than the full start. Traverse the actual Python objects for
   all eight receivers, including selectors, priority caches, pending
   inputs, clocks, alarm and majority. Report shared lookup storage
   separately. Exclude evaluation traces, input stream, runtime and
   temporary work buffers from this measure. This is a resident state
   comparison. Process memory is outside this measure.
2. Allow at most **one percentage point** extra errors per cohort on
   lifetime, live 385–640, live 385–1,024, common strict votes on that
   last interval and frozen current-rule tests at 640 before revision
   and 1,024. One unresolved receiver guessing among 64 costs roughly
   0.78 percentage points. Allow at most one fewer exact leader at each
   test. Require each revised arm to make fewer lifetime, late live (385–1,024), common strict
   and final errors than Fixed. Report individual reversals and early
   losses separately, including 1–128 and 129–256.
3. Require zero false alarms on Static and Hidden or before the change
   on Changed in the primary arms. Hidden late and final error rates
   must each stay within two percentage points of half. Treat violations
   as a reason to investigate before a recommendation.

Separately, does the Senders advantage repeat with six from the start?
Use C70's preference test within each cohort. SixReset must beat Six on
Changed late live, common strict and final errors, keep at least as many
exact final leaders, solve at least half and avoid false alarms. Ties on
error measures fail. Check whether access rose by 640 or 1,024, and
report misses, exact old leaders and stale forecasts. Distinguish a
replication failure from a cost of starting with six.

## Checks

Compare training inputs, open tests, alarms, all votes, lists, stages
and scores of the two full starts to the pinned C70 archive on earlier
seeds. Verify the first 128 compact forecasts against Fixed and the
first ranked lists against the corresponding full starts. Inspect
surviving pair histories, first access to the true pair and losses
introduced or prevented on identical scenes. Keep ties and demotions
in the main scores. Report hypothetical majority fallback separately.
Stop on archive drift, failed storage accounting, unequal pair calls,
disagreement in independent replay or a failed repeat. CPU only.
Repeat into a new directory. Keep the closed exam sealed.
