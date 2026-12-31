# F563 · Skip a lookup if the longer history already explains recent words

[F558](../00558-recsa-protected/README.md) lost a little probability
on nearly every intact history. Can a reader decide to avoid these
lookups **before searching**? Score already visible text with the
same local models, then abstain if the longer context predicted
it substantially better. No learned classifier or availability label.

## Retain the F558 forecasts and prior guarantees

Use all F558 open story triplets with their 128 scored subwords.
Replay their frozen local scores and top-hit reads and select among
them causally every 32 predictions. All past forecast outcomes are
the true words. Never consult a distant score when skipping it.
No new training. Repeat earlier qualifications and pin archive hashes.
No use of the closed exam.

Define margin as total bits paid by the short local context minus
total bits paid by Local512. An advantage of four bits means the
long reader assigned at least 16 times as much probability to the
recent observed sequence. At the first decision, score the latest
32 *already visible* IDs. Use the Local96 and Local512 prompts
that would be fed into the reader at that step, with the latest
32 positions serving as targets rather than inputs to themselves.
Therefore the first of these words has 64 or 480 predecessors.
These predictions are also available from causal intermediate
positions in the local reader. Measure their logits separately in
this replay and check against one joint forward pass on a pilot.
For later decisions use the exact 96 and 512 prices of the
previous scored block. Never use the current block's prices to
decide on retrieving for it.

* **Always** repeats F558. Keep Local, its long versus short
  odds, and the 12.5% Read prior as before. Reset inner Read on
  every 32-ID block. When a read is skipped, issue the local
  mixture for both branches so the outer odds do not move.
* **History** skips if the cumulative margin over all preceding
  blocks, including the already visible block, is at least four
  bits. This includes no intervening memory predictions.
* **Blind** always reads at the first opportunity, then uses
  cumulative past 96 and 512 forecast prices only, ignoring the
  first visible block entirely. Compare to History as a cheaper
  secondary candidate.
* **Latest** uses only the most recent complete 32-ID margin.
  **Equal** uses History with zero as the threshold. **Rotated**
  applies History on another trial from the pooled set, rotating
  the 6,144 trials arranged in three consecutive
  groups of 2,048 by 1,024 rows. It serves as a matched call
  count control across all three placements together. It has
  access to the same previous time steps only.

## Decide and check

Primary History must retain 85% of F558 savings versus Local on
Interrupted and 85% of the Interrupted minus Removed difference,
with lower bounds at least zero for both paired margins. Require
no more than half of Intact calls and at most 80% of all calls
including upper bounds. Require .003 bits improvement on
Interrupted over Rotated with positive lower endpoint. Mean
extra cost must stay at most .005 on Intact and Removed versus
Local512, including upper bounds. Test Blind separately on the
same criteria with its own rotated control. Use 5,000 paired
bootstrap samples of linked pairs of triplets (row i and i+1,024),
seed 5631. Point misses are negative. Interval-only misses are
inconclusive. Other variants are diagnostic.

Measure the fraction of intact stories harmed and all resources
separately. Include 64 extra vocabulary projections for the
first visible scores and the actual extra prompt work in replay.
A lower call count alone gives no wall time result. Check future
mutations, visible-only logits and a supplied-address pilot as
in F558. Validate on and off endpoints, repeated skipped blocks,
control rotation, prefix evidence, timing, threshold logic and
sequence bounds. Reexecute in a fresh process. Use a separate CPU
derivation from joint likelihoods for decisions and statistics.
