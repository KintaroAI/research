# 00060 · Should a locally supported leader keep its two inputs?

**28 December 2026** · [C69](../00069-supported-pairs/README.md) · [C68](../00068-reopen-links/README.md)

C68 reopened useful XOR inputs with cumulative evidence. Its last
three revisions also discarded seven exact leaders. Two losses at
512 caused 237 of 373 final errors. A third unsolved case had lost
its exact leader at the initial cutoff. Can local votes prevent
the later losses? A protected rule could also be obsolete.

## One exception to ranking

Replicate C68 Cumulative with identical streams, decisions, clean
feedback, pair checks and Reserve votes. All restricted methods first
select the same four senders at 128. The **first cutoff stays fixed**
to isolate later revisions. At 256, 384 and 512 only, compare

- **Cumulative** keeps the four highest Adjusted scores, as in C68.
- **Support** reserves the current leader's two sender positions if
  all four input patterns have been observed and some one of the
  existing ten two-input rules agrees with every local report since
  this pair entered. No minimum age beyond full coverage. Inspect
  only this leader's counts. Do not name the rule to the learner.
- **Always** reserves the current leader's two positions at each
  revision regardless of rank, support or demotion.
- **Open** keeps all 276 pairs as a costlier memory reference.

Fill remaining slots in descending cumulative rank, ties by ID.
Protection affects eligibility for the coming interval only. Never
force a prediction or freeze votes. Recompute eligibility each time.
Evict before admitting, reset entrants and keep all survivor histories.
All methods compute the support bit and sender rankings, using 24
sender counts per receiver per scene through 512. Each receiver
predicts before feedback using a leader and checks one challenger.
Charge for ranking, support tests, calls, peak and later pair storage
and training CPU. Track when reserving slots actually changes a list.

## Matched environments

Reuse all C68 seeds 6501, 6502, 6601, 6602, 6801 and 6802.
Add 6901 and 6902 as a separate fresh block. Use the same independent
fair inputs throughout, eight receivers, 640 scenes and a shared fresh
256-scene probe per seed. No learner sees the layout, roles,
switch time or test results.

- **Static** predicts XOR of adjacent originals on the ring. Check
  Cumulative and Open against C68's Independent traces and scores.
- **Changed** matches Static through the revision after 384. At
  **385** shift each target forward one position. Receiver j now
  needs originals j+1 and j+2 modulo eight. One old input is still
  useful. No cue, evidence reset or extra revision. Only 128 changed
  examples enter the last ranking against 384 older examples. Score
  each prediction against the rule in effect. Evaluate both rules
  from the switch through 640 without feedback on the probes.
- **Hidden** predicts the stable XOR of an inaccessible ring,
  checking against C68's Hidden histories.

## Decision and verification

The main measure is final frozen errors per 2,048 fair predictions
per seed. Count late live errors over the same number at 385–640,
including the two halves, lifetime errors, strict votes, fallback
effects and paired corrections and losses. At each revision count
eligible and exact leaders before and after. Track new access,
time to stable exact use through the next interval, and failures.
After the change count old exact leaders still forecasting, errors
when old and new rules disagree and final exact new rules.

1. For a stationary benefit require zero later evictions of exact
   leaders by Support, lower total late, common strict late,
   lifetime and final errors than Cumulative on earlier Static
   streams, with no seed worse on late or final errors in either
   block. Require no aggregate increase in the four counts on fresh
   streams. A fresh block with no threatened exact leader leaves
   independent evidence for protection unresolved.
2. Attribute a benefit specifically to checking support only if it
   also beats Always in aggregate on late and final Static errors
   in both blocks. Report how often incomplete or conflicting
   leaders are kept under Always and how often Hidden fools Support.
3. For a general recommendation also require no aggregate increase
   over Cumulative in late or final Changed errors and no fewer
   final exact new leaders in either block. Require at least half
   the receivers in each block to end on the new rule. Otherwise
   restrict any recommendation to stationary inputs and report
   the observed change cost separately from shared failures.

Stop for archive drift or disagreement with independent reconstruction.
Use CPU and open probes only. Require a fresh repeat matching the
evidence, summary and offline viewer byte for byte. No tuning, new
conditions or extra seeds.
