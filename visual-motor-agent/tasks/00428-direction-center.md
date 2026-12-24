# Task 00428 · Can unlabeled centering recover the original direction classifier?

Test the explanation that a common shift of the final Transformer block accounts for much of the early loss of first-move accuracy seen in [vm-00412](../00412-direction-probe/README.md). Use only the four existing full vm-00411 sequences. Keep vision, Transformer and vm-00412's end-of-teaching L6 ridge classifier frozen, including its intercept. No new training, seeds, replay of demonstration streams, action selection or closed exam.

## Calibration and evaluation

- Use Ordinary, Lower LR, Random 10% and Random 30% at the taught checkpoint (100k) and 32, 500, 10k and 200k updates away. The first 100k away were Discs, the next 100k Breakout. Primary check at 10k away, when vm-00412 found a large gap for all methods. Include all methods even when the original classifier works.
- Enumerate all 1,260 ordered cursor and target pairs on different cells. Exclude the 180 test pairs and all 228 classifier fitting pairs by identity. Use the remaining 852, once each, without commands, label selection, actions or outcomes. Generate the same blank-strip boards for both means. They can share layouts with earlier Transformer practice. This is an offline calibration using the known cursor domain with complete coverage of the remaining starts.
- Calculate the mean of 768 L6 activations across those 852 boards at teaching and again at each check. Each board is repeated unmarked for 24 frames. Use the same four top-row forecast tokens as vm-00412. Add the taught mean minus the current mean to each original held-out activation, then apply the unchanged taught classifier. Use float64 for means and classification. Require the correction at teaching to be zero. Also verify that adding the equivalent four constants to the old directional scores gives identical decisions.
- Reuse the original 180 test inputs and the fixed and fully refitted predictions from vm-00412. Score only after calibration. The refitted benchmark used 228 labels. Do not tune on the test boards. Compare the unchanged native first moves and clicks from the parent for context only. No controller or new trajectories.

## Decision

Report balanced accuracy across Up, Down, Left and Right, raw agreements with the horizontal-first teacher, moves reducing distance, class confusions and paired gains and losses. Predefine a material improvement as at least 10 percentage points over the original fixed reader. Count a strong recovery if it also reaches at least 80% and is no more than 10 points below the fully refitted reader. Compare with the original and refitted readers even if a threshold is missed. Use unrounded scores. Treat outcomes as descriptive evidence from one sequence per method. A direction-only reader cannot establish that navigation or clicking recovered.

Independently check exact calibration membership, frozen extraction, references, predictions and scores. Produce a viewer, chart and video, review the write-up, and verify reproduction from the source tag before publication.
