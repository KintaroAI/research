# 00108 · Can the visual selector resume learning after 48 updates?

**29 December 2026** · [C117](../00117-release-selector/README.md) · [Admission](00108-release-selector.json)

[C116](../00116-recursive-reuse/README.md) lost a fitted visual selector
on one of two Contrast starts when it trained alongside a fresh upper
cell. Freezing the selector solved both starts at 48 updates. Did the
timing matter? [C80](../00080-local-readiness/README.md) showed why
exposure and work must be checked separately from timing. Test a fixed
delay on the unchanged task. Leave adaptation to a new mapping for a
separate study.

## One variable

Use [C116's protocol](00107-recursive-reuse.md), restricted to Contrast.
Keep both C113 lower networks frozen. Keep the C115 All selectors at
step 512 as the starting weights. Share one selector between the two
boards. The same upper cell learns from scratch. Use Adam at 0.005 for
240 updates per fit. Change only the first step on which the selector
can update.

| Arm | Upper steps | Selector steps |
|---|---|---|
| Frozen | 1–240 | None |
| Immediate | 1–240 | 1–240 |
| Delayed | 1–240 | 49–240 |

Keep the upper optimizer state at release. Start the selector's Adam
clock on its first update. Verify that Delayed and Frozen are identical
through 48 including upper state trajectories. Count the actual selector
updates with changed weights, maximum and final Euclidean displacement
from the initial selector, the number of optimizer scalars and CPU
time. Match labels, scenes, forward evaluations and upper updates.
Selector backpropagation differs. Also compare Immediate after its first
192 updates to Delayed after 192 selector updates. This comparison
equates selector update counts. The upper state, data segment and
elapsed practice differ.

## Known and new starts

Replicate 11601 and 11602 with their C116 initial weights, streams,
requests, keys, hard predictions and evaluation. Require agreement
with both C116 Reuse and Continue on every archived training weight,
all pre-update scores and all five saved test summaries. Complete
these checks before proceeding to fresh starts.

Then use 11701 and 11702 to seed the **new** upper weights, shuffled
request schedules, markers, cue placements and backgrounds. Keep
the corresponding 11601 and 11602 lower networks, fitted selectors
and symbol keys. Apply C116's offsets to the new seeds. For A and B
respectively add 10000 and 20000 for training boards, add 30000 and
40000 for training cues. Add another 40000 to each for held scenes.
The fresh starts test a second experience with the same two visual
systems. Do not treat them as new fitted selectors.

As in C116, train on ten shuffled rounds of 24 cross-family requests.
Present all 256 marker assignments on one paired scene per update.
Every question asks which board alone has differing markers or whether
the two comparisons agree. The only feedback is the final answer.
Score before updating. The upper reader gets the two signed comparison
messages, their roles and a constant. Both routes score all 12 ordered
choices. Train by marginalizing the candidate probabilities, test
on the top ordered route. The closed exam stays sealed.

Use 24 held scenes per start. The 12 same-family combinations are
withheld, yielding 73,728 answers. Score the 147,456 answers from
practiced combinations separately. Evaluate on odd marker and symbol
offsets, each placement twice per role and corner. Training uses even
offsets. Evaluate the upper task at 0, 24, 48, 49, 52, 72, 120, 192 and
240 updates. Evaluate standalone symbols and ordered routes after
**every** update from frozen snapshots. All held evaluations are
offline. They never select weights, schedules or release times.

## Prerequisites

Requalify the C116 lower paths and analytic upper reader on the same
setup bank (11600, 26 even and 24 odd scenes), including its pose,
marker, address, visual comparison, control and role-swap checks.
Repeat the full 186 checks on the pinned upstream components.
Reconstruct the first 24 C116 Continue updates on each original
Contrast start, matching all 25 parameter snapshots and all 24
pre-update scores. On the original 24 held scenes reproduce 11601's
48/192 individual addresses, 48/288 ordered routes, selection of
the bottom pair across all 288 requests and equal-only predictions
on all 221,184 answers. Require 11602 to retain all addresses and
ordered routes. Check both via independent reconstruction.

Test the optimizer boundary on a separate fixture with the full
selector and upper cells. Require unchanged selector weights through
48, changed weights after 49, first Adam step for the selector and
49th for the upper cell. Verify that Frozen stays fixed and Immediate
has taken 49 selector steps. Stop for any failed gate.

## Decisions

Use C116's final gates unchanged. Each split needs ≥99% correct,
≥95% in every request pair × ordered outcome subgroup, ≥96% perfect
256-answer tables, ≥99% accuracy after swapping the two upper
messages, 48–52% on the original labels after either single-request
complement and ≥98% change or stability when required. Each role
needs ≥99% standalone addresses and ≥99% ordered routes. Report all
answers and answers with both unordered routes correct. Verify a
missing-marker witness for every wrong unordered route at the upper
checkpoints. Do not score empty subsets as perfect.

Define lost routing as fewer than 99% correct addresses or ordered
routes on either board. Define collapse separately as choosing just
one unordered pair across all 288 held requests. Report first loss,
first collapse and minimum hits over the full trajectory. Define
retention after release as no lost routing at any update from 49
through 240, final task gates passing and a nonzero selector movement
after release. A motionless selector is inconclusive for release.
Report all results even if the upper reader is imperfect at 48.

Call the known rescue successful only if Frozen passes at 240 on
both starts, Immediate repeats its original routing loss on 11601,
and Delayed retains both. Evaluate fresh starts separately. Require
both Frozen controls to pass at 240, at least one final Immediate
routing loss and Delayed retention on both before calling a fresh
rescue. No Immediate losses leave fresh protection untested. If a
Delayed arm fails on a working Frozen start, report that failure.
Use only descriptive evidence for any other outcome. Never infer
adaptation on a stationary task.

One CPU comparison. Use up to two compute threads and 60 minutes
from ledger start. Stop on a failed setup, changed frozen component,
mismatch with prior runs or independent reconstruction, missing
groups, leakage, a completed comparison or the deadline. No tuning.
