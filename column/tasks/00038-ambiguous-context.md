# 00038 · Can a preceding cue resolve two valid readings?

**27 December 2026** · [C47](../00047-ambiguous-context/README.md) · [C46](../00046-split-effects/README.md)

## Measure the limit first

Add `BAB` to the four generator words `AB BA AAA AAB`. Enumerate
all 14- and 15-move strings of five to seven groups. Report multiplicity.
Keep every raw string with exactly two legal readings. Give each the
same probability. For each of the six C44 operations, test every
starting group valid in both readings. Compare edited permutations of
all 36 board positions. Report identical spans, shifted spans with equal
effects and conflicting effects before fitting a selector. Count each
matched request once. On agreements both answers pass. At a conflict
even an optimal answer from the raw moves and edit can satisfy only
one of two equally probable worlds. Check the unedited maps too.

## Test a noisy preceding cue

Use the final frozen C44 Infer operations and weights on seeds 0 and 1,
CPU. Keep C46 Mean and Best with all twelve spellings as descriptive
references, two draws from Random(4700+seed) in sorted raw order.
For the controlled context comparison supply the same five-word list
to all selectors. Generate the two candidates from the current moves.
This isolates selection from dictionary discovery. Order candidates
by their tuple of piece lengths. When the learner ties, take the
candidate with larger C44 probability product, first on a tie.

The separate preceding events are X then Y or Y then X. On seed 0,
XY accompanies the reading with more BAB pieces three times in four,
and the other reading once in four. Reverse the association on seed 1.
Where BAB counts tie both cues are uninformative. Neither the preference
nor the reliability is given to the selector. The context is synthetic.

Fit just two rows of five integer word weights from zero. For each
14-move string once, in sorted order, use Random(4710+seed) to draw
a uniform hidden reading, a cue draw in range(4), a uniform common
request and a uniform exploratory reading, in that order. Commit to
the reading before revealing the request. Receive only a match bit
for its edited board. Add the chosen minus alternative word counts
to the row for that cue on success and subtract on failure. Even
equivalent edits supply the bit. No group labels or access to the
other result. Save the trace and freeze before any 15-move decisions.

At test choose the reading with higher total word weight for the
observed cue before seeing the edit. Compare direct use of the cue
with hiding it (sum both rows), breaking its association (each order
equally often for each reading) and swapping it. Keep weights, options
and requests fixed. Evaluate the exact cue distribution with four
equally weighted draws per reading. Count distinct strings and edits
separately from repeated outcomes. Report the ceiling with the cue,
including any cases without a preference. Separate 15-move strings
outside the old four-word C46 census. No test-time updates.

## Decision

On 15-move requests where the two maps conflict, require cue use to
beat 50%, hiding and independent cues on each seed. Reversing the cue
must reduce accuracy below 50%. Require all equal outcomes to survive.
No conflicts, no training support, ties or inconsistent seeds leave
the claim inconclusive. Stop on a changed source, leakage, nonidentical
inputs or edit opportunities, changed frozen state, an exceeded ceiling
or failed independent enumeration. Stop after this comparison. No
additional training, tuning or closed exam.
