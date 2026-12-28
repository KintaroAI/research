# 00071 · Can a lower cell decide when to stop learning?

**28 December 2026** · [C80](../00080-local-readiness/README.md) · [C79](../00079-concurrent-messages/README.md)

C79 solved all 32 paths with two supervised learners running all
the time. At the staged update budget only 19 paths worked.
Can each lower cell stop on its own evidence and give another
upper receiver its two checks?

## One decision per lower cell

Repeat C79's layouts 7401, 7402, 7901, 7902. Add 8001–8004 as
a separate fresh group. Keep its 2,048 practice scenes, upper
message slots and targets, distractors, starting candidates and
512 recipient and 512 donor scenes per layout. No test feedback.
A lower receiver predicts adjacent XOR on a hidden eight-bit ring.
The upper target is parity of four raw bits. The upper learner
sees the eight actual forecasts mixed among 16 distractors. All
predictions precede any feedback. A training receiver gets one
local correctness bit and checks two pairs. Frozen lower cells
send actual predictions without new feedback.

Retain Six's six histories, four inputs and ordinary revisions
every 128 updates. At each block end, before any revision, call
a lower cell ready if its current leader has at least 32 reports,
has seen every pattern, and fits a two-input rule without a single
contradiction. This is C70's trust test. Use no task IDs, true
pairs, specific rule sign or downstream results. One independently
shuffled assignment per layout pairs each lower budget with an
upper receiver without consulting their input roles.

- **Ready** freezes each qualifying lower leader separately at
  the first such check. Start its assigned upper receiver from
  scratch on the next scene. Unready lower cells keep learning.
  No forced deadline. Any upper receiver still inactive when
  scoring uses the untrained zero forecast, counted as unsolved.
- **Yoked** takes each lower receiver's stop time from Ready on
  the next layout in the group, wrapping at four. Keep the same
  local assignment. This matches release times, total upper and
  lower updates and frozen lower reads in aggregate within group.
  This control uses logged decisions from another run.
- **Staged** switches all eight budgets at 1,024 as in C79.
- **Concurrent** runs all 16 learners from scene one to 1,024,
  using the same update and correctness budget in half the scenes.

Each method pays 32,768 pair updates and 16,384 feedback bits.
Count all 24 sender updates on every training step including
the last block. Count rankings, support checks, actual reads of
frozen lower leaders, training CPU and peak active histories.
Keep evaluation and logging separate. Compare Ready with Staged
at matched environment exposure, too. Earlier release spends more
frozen reads and gives upper learners more reports.

## Decision criteria

Use the full fixed probe after each 128-scene block before any
new ranking. Track first stable six and eight exact paths, with
a missing milestone charged one block beyond 2,048. Exact needs
the intended upper and both lower leaders with all four votes
right. Track lower probe scores before and after freezing,
mistaken stops, noisy upper inputs and contradictory reports,
live mistakes, ties and common untied late mistakes. Replay
whole-message and distractor-only interventions at the end.
Record live upper opportunities. Missing opportunities in the
last 512 scenes fail the late criterion.

1. Require C79's positive limits for Staged and Ready on each
   layout. At least seven exact lower leaders, six complete
   paths, 85% recipient accuracy, 80% late live, 1,800 donor
   disagreements, 80% joint successes on those and at most
   10% distractor flips. Ready may trail Staged by at most ten
   points on late live or frozen accuracy. If Staged fails,
   leave the reference comparison open.
2. To recommend Ready require no false stops (wrong pair or
   table) and no additional final lower errors versus Staged
   in each group. Require fewer live late and final upper errors
   than Concurrent, fewer lower updates than Staged, and median
   time to sustained six paths at least one block earlier than
   Staged in each group. One block is the resolution of the test.
3. Credit matching the timing to the local learner only if Ready
   also has fewer final upper mistakes and fewer incorrect stops
   than Yoked in each group. Report every loss and distinguish
   active learning from lucky prior access. No general claim
   about noisy feedback or arbitrary decompositions.

CPU only, open probes. Pin C79 on the four earlier layouts.
Stop for mismatched histories or budgets, broken timing, failed
independent replay or nonidentical repeated summary, evidence
or viewer. No tuning or additional conditions.
