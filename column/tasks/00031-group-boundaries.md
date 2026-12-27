# 00031 · Does the placement of group boundaries matter?

**27 December 2026** · [C40](../00040-group-boundaries/README.md) · [C39](../00039-recursive-actions/README.md)

C39 kept the same actions and feedback, but removing the grouping also
increased the number of candidate windows. Test whether the six-call
representation helps because its boundaries match the hidden operation.

## Matched replay

Use C39's open archive on CPU. Keep both seeds, every primitive action,
trial order, 1,280 examples per cue, frozen maps, six cues, success bits,
test tiles and targets fixed. No new interaction or reward queries.
Run C39's pooled Pearson scorer from empty counts in all three conditions.

- **Aligned** replays C39 Recursive with the original six calls.
- **Recut** expands the same six calls, shuffles the six lengths within
  the trial and partitions the unchanged primitive string at the new
  offsets. Use one Python Random(4000 + seed) stream in trial order, one
  shuffle per path shared by all cues. Allow unchanged draws. Preserve
  the original four symbols and encode other pieces using defhijkl in
  order of length, then spelling. Compile each piece from A and B.
- **Flat** replays the same unsegmented A/B sequence as C39.

Only the displayed sequence, its executable maps and the final success
bit are available to a cue's scorer. Keep all contiguous windows, pooling
identical permutations at equal token length. Use C39 ties and report
candidate counts, distinct strings, actual token inventories and windows.
Both segmented arms have 21 windows per trial. Recut can create new token
types including ones equal to a target. Measure these and identify
single-token wins. Do not assume equal memory or full compute.

Count original interior cuts lost by absolute primitive offset and paths
unchanged. For each hidden span count preservation of both endpoints and
the original number of tokens between them, also among successful trials.
Treat placement as evaluator-only. Log effect and, for segmented histories,
length recovery at 64, 256, 640 and 1,280. A matching count of recut tokens
does not establish recovery of the original segmentation.

## Decision and stop

As in C39, freeze the final winners. Test gC, guC and wgC on the 192
tiles per seed, including full intermediate grids, donor swaps after
the first internal step and unrolled equivalence. Check the aligned and
flat choices and test outputs against C39. Primary outcome is transfer
on guC and wgC at 1,280. Count cues as well as predictions. Report AA
separately since only that effect was absent from both C39 action sets.

Credit alignment if Aligned beats Recut in each seed by at least one
cue (384 transfers per seed, the smallest nonzero effect here). Apply the
same two-seed rule for any Recut advantage over Flat and for the separate
half-turn comparison. A tie on either seed leaves that advantage open.
If Recut matches Aligned on both seeds, exact alignment was unnecessary
at this budget. Partial alignment can survive randomization. These tests
cannot establish that arbitrary compression works. Stop after these
three histories on the two original streams. Inconsistent archives,
changed histories or baseline drift invalidate the comparison. No tuning,
additional seeds or closed exam.
