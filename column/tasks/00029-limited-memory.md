# 00029 · Can four active candidates replace a bank of 22?

**27 December 2026** · [C38](../00038-limited-memory/README.md)
· [C37 sampling](00028-uneven-exploration.md) · [C36 mechanism](../00036-discover-groups/README.md)

Use C37's exact open trials and frozen models on CPU. Test whether local
competition can retain the useful operations while making room for new
candidates. No new exploratory actions, reward queries, examples or seeds.

## One restriction and two replacement controls

Give each cue four slots. C36's pooled bank kept 22 combinations of length
and pixel permutation per cue. Four slots fit fewer than one in five. A
slot stores one permutation, an observed representative spelling and five
integer counters for Pearson correlation since admission. No evicted
statistics or compiled string cache. Count windows, link compositions,
slot checks, evictions, admissions and changes of leader. Keep audit histories
outside the learner. No earlier trial can be revisited after an eviction.

For every six-action trial generate the 21 contiguous windows including
overlaps. Merge occurrences within length by exact equality of the 36 frozen
links. The first trial fills four slots. Before the first result of each
subsequent 32-trial block, invite the first nonresident window in a shuffled
order, with no access to its outcome. A complete block allows half the first
C36 checkpoint for a challenger and about eight successes at C36's event rate.
Shuffle indices for each admission via Python Random with
`380000 + seed * 2000 + one-based trial`. All limited arms and cues in a
seed see the same order. Their first nonresident may differ. No label,
target span, future observation or previous result affects the permutation.

- **Merit** replaces the lowest correlation. **Clock** replaces a slot
  cyclically, starting with slot zero.
- **Fixed** keeps the initial four. All three rank by Pearson correlation,
  assigning zero to undefined scores. Tie breaks favor shorter sequences
  then ascending alphabetical order. Merit evicts the last in that ranking.
- **Full** independently reconstructs the unrestricted pooled control.
  Count absences before the first occurrence as zeros for Full only.
  Other arms start statistics on the admitting trial, including reentry.

## Decisions and stopping

Record at 64, 256, 640 and 1,280 trials per cue on both seeds. Check Full's
choices and counts against C37. Separate effect recovery from correct length.
Evaluate winners frozen, with gC, gAC and BgC, intermediate tiles, final
answers and donor swaps as in C37. Check for disappearance and reentry of
the correct length and effect separately from whether it wins.

At 1,280 require Merit to match the C36 noiseless standard of all four
correct lengths and effects per seed with unique winners, exact isolated
and transfer predictions and all interventions correct. Require Full to
pass the same gate for a claim of lossless compression. Credit replacement
separately if Merit beats both Clock and Fixed on transfer in each seed.
If the intended candidate was never admitted, separate search failures from
a poor score or premature eviction. Report ties and all misses. Missing
or inconsistent input, unrestricted control drift, state over budget or
evidence leakage invalidate the comparison. Stop after these arms on the
two original streams. No tuning replacement intervals or retests on new
trials. No closed exam.
