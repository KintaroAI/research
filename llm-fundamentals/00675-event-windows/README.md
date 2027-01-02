# F675 · Can overlapping windows preserve an event across cuts?

**In progress** · [Plan](../tasks/00663-event-windows.md) · [Campaign](../../EVENT_SUMMARIES.md)

With the F674 writer frozen, how much do repeated views at the text and summary levels change recovery of the three exact word occurrences?

Leave the archived F674 refit and its calibration untouched. Reuse its 10,240 fourth-block cases at all eight offsets as development data. Score fixed width-eight windows without padding or wrapping. The evaluation rotates the passage as before. The writer never receives the shift, event location or target.

## Overlapping text and summaries

Enumerate text windows at strides 8, 4, 2 and 1. Compare stride 4 to a same-cost schedule using all windows ending at a period, then both edges and enough stride-four starts in ascending order to reach 15 distinct windows. Also isolate period-ending windows alone and a 15-window schedule where only period-ending candidates can win. Record this corpus shortcut explicitly. Every scheduled window outputs the original 12-byte message. Keep source offsets for scoring only. Compare disjoint parents (width 4, step 4) to parents reading four adjacent messages every two messages recursively, stopping with one root. Include a partial last group as needed. Select by summed strengths, ties left. Verify flat maxima and source identity at both settings. Count windows, internal messages and repeated child reads. Report logical encoder work separately from measured cached runtime.

## Gate and decision

Check immutable inputs, tokenization and all template groups. Replay the fixed F674 winners on 256 examples per offset, including false matches from filler. Push known answers, reversed identities, ties and right-edge winners through the real merge. Require full coverage with stride one. Stop on any broken check. Test one frozen model only with a 45-minute cap.

For each shift count exact source occurrences, apparent answers from elsewhere, geometric coverage and whether any candidate actually chose the three true positions. Report matched gains and losses relative to the fixed cuts and worst template. A useful repair must preserve at least the 10,232 aligned successes and reach the earlier 75% long-passage floor at every offset. Report separately whether any of those original successes move. Require every one of the 81,920 root decisions per schedule to match under parent overlap, or investigate the merge before drawing conclusions. Failure to find a schedule clearing the floor means the boundary problem remains open. No tuning or fresh confirmation claim here. A second comparison will check whether a parent that needs two events benefits from overlap.
