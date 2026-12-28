# F108 · Should a backup vote whenever it runs?

Proposed on 28 December 2026 before replay. [F106](../00106-earlier-checks/README.md)
moved the first vote earlier with recent errors. At half the backup forecasts,
periodic votes still beat all three checked schedules on spelling returns.
The active pair may be able to place checks well but then waste calls while
waiting for confirmation. Or the chosen blocks may themselves be poor.

## Change only permission to vote

Replay all twelve F106 histories, seed 2701, on CPU using the pinned F98,
F100 and F106 open archives. No training, new data or closed exam. For
each of the three schedules compare requiring a win in one of the previous
two paid checks (F106) with always voting on exactly those paid blocks.
Change permission from the save onwards, including on the incoming stream.
Recompute the entire probability history for each condition. Preserve all
other rules, including the sibling split and merge and 1/256 switch rate.

Use Fixed, Lag and Recent with offsets 0, 8, 16 and 24 after excerpt 16.
Fixed with every vote must reproduce Clock. Lag sees the error signal 128
targets late. Recent sees the pair's last eight completed losses compared
with the preceding 128. Keep F106's 0.03 margin and advance a check only
within its 32-target frame. Generate all decisions from earlier observations
and compare with the archive. Never show the scheduler labels, change times,
future targets or unpaid backup losses. Carry timing and probabilities across
boundaries. Branch each of the 32 alternative visits per skill from the same
final state within its condition. Require exactly 16 paid targets per frame
in H and every visit. Checks count once even if voting. Count both moving
predictors throughout. Storage and update histories stay fixed.

## Decision and limits

Average offsets equally within each case. Compare every vote with its checked
control on mean G return loss at 128 after i/o, the four swap histories and
the 32 shared passages. Report the first 8, 32, 64 and 128 targets, onset
of voting, phase sensitivity, stream H and G, S and H visits, including
costs. Credit Recent's timing only for lower mean G loss after i/o than both
Lag and Clock with all paid votes. Adopt only if it also improves over
checked Recent and every case passes. Passing requires mean stream H loss
and each 128-target visit mean within +0.03 bits per character of Always
and the exact half budget. Compare the other two matched pairs descriptively.
Use the four swap cases only if Never loses over 0.03 to Always in each.
Stop as inconclusive on failed controls, unequal access, nonfinite scores
or disagreement in the independent reconstruction. No retuning or extra arms.

## Separate hindsight diagnostic, unavailable for deployment

After recording the causal results, ask whether even perfect timing could
meet the margin on G after i/o. Hold the four end states from Recent with
every vote in each swap case. Exhaustively score these alternatives through
the same filter, accounting for all later probability changes.

- Use one best common mask for all 512 visits, then the best per visit,
  from 1,296 masks with two of four blocks in each frame.
- Keep the same starting states and allow eight of sixteen whole blocks
  anywhere in a visit (12,870 masks).
- For an optimistic lower bound on loss even with different earlier histories,
  allow up to eight blocks (39,203 masks) and any mixture just before target
  one. For a fixed mask, the probability of the full sequence is linear in
  this initial mixture. Maximize over the three pure starting experts, merging
  the backup into its sibling when off. This includes any allowed split.

Use all 128 target outcomes only here, including unavailable backup scores.
This diagnostic can rule out some timing constraints on these open visits
or show room for improvement. It cannot establish deployability. Restrict
the bound to this filter and these aligned whole-block votes. Check it
against direct scoring on known masks, reconstruct the optima separately
and require the stated relaxations to preserve or lower mean loss. Keep the
diagnostic in a separate command, with no path back to the live schedules.
