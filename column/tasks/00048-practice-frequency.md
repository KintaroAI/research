# 00048 · Can correcting for uneven practice save a learned pattern?

**28 December 2026** · [C57](../00057-practice-frequency/README.md) · [C56](../00056-prototype-swaps/README.md)

Changing votes alone sufficed for 515 of the 607 focal losses in
C56. The left group in that run received 19, 8, 24 and 13 examples
despite equal underlying frequencies. Can it correct for that using
only its own feedback? A confound is differing difficulty within
each class. A frequency correction cannot repair biased coverage
within a label.

## One readout change

Use C55's two saved seeds and all four policies. The reference is
the original step 16 model. Score the original and corrected step
64 models on the same held-out 4,096 scenes per seed. No fitting,
new examples, or changes to the practice policy. Use CPU, one thread.

For a cell subtract the unit prior from each count. Sum its observed
counts over prototypes to obtain the number n of answers for each
label. Divide observed counts by (n + 1) for the corresponding
label, then rescale each prototype's row to preserve its total
observed mass. Finally add back the four unit priors. Empty rows
stay empty before the prior. Pure rows should be unchanged.
This tests an equal-label prior. The model cannot see any
unselected labels, other group's counts, or evaluation feedback.

Use the unmodified model and a wrong-label control. Reassign
the four divisors to incorrect labels in all nine derangements,
consistently within a group. Average scores over all 81 independent
left and right combinations. No ensemble of forecasts. Keep every
prototype, selection, amount of evidence and test scene fixed.

## Decisions and costs

- On seed 42 Warmup left pattern 1, call it a targeted repair if
  it restores a strict majority of the 607 observed losses and
  beats the average derangement on those losses. This extends
  C56's majority rule. Track any fresh mistakes as well.
- For a live Warmup test, also require strictly lower joint Brier
  than both controls on both seeds, no net reduction in correct
  pairs on either seed and preservation of a majority of the
  original gains since 16 in both. Mixed directions or ties on
  strict criteria are inconclusive. A clear loss against the
  original on both seeds is harm. No retuning on a miss.
- Check the other policies by the same network criteria separately.
  Report Random and Periodic directly and show worst-pattern
  accuracy. A gain on this selected failure cannot stand in for
  improving the deployed policy. The 81 reassignments share data.
  Archive per-pattern and joint gains, costs and individual controls.

Stop for any mismatch of C55 intact results, a broken mass constraint
or independent verification failure. Keep the closed exam sealed.
