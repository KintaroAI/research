# F516 · Does the short virtual distance work with a learned search on other stories?

Use F452's 384 other open stories at 16K. Apply the q−128
candidate from F511 to the learned Group proposal and compare to
the same proposal at its original positions. The motivation is the
90/128 result with a supplied address on F511's first stories.
Keep the same age for every example in both placements. The query
time is given. There is no intervention at any other position.

## Method

Reconstruct F452's two edits and placements. Use its archived
F444 content tree search and full Scan proposals. Both are selected
from eligible detected mentions at least 512 positions before the
query. Verify that the two edits supply the same locator inputs.
At question time replace the one corresponding older summary with
its eight aligned raw keys and values at positions q−128 to q−121.
Keep the prior mass fixed. Fall back to unchanged attention if
already in the exact band, using the F512 operator. All four layers
and all heads open the same group. Nothing may depend on which
placement was used or on the true cue. For the unshifted GroupOld
control use actual positions. Freeze all weights and use the same
batching as F512. No adaptation.

## Checks and decisions

Use the 384 interrupted stories and the same 384 intact stories.
Require Group to gain at least 30 strict paired answers over Age4
and GroupOld on the interrupted questions with positive paired
95% lower bounds. Require retention of at least 90% of the same
Age4 wins on the intact questions. Compare to Scan separately,
asking whether Group preserves at least 80% of Scan's interrupted
wins by intersection with fewer address comparisons. Report the
fraction of the correct groups found, conditional usage, intact
and interrupted changes, full vocabulary first choices and both
edits winning full vocabulary. Use 5,000 paired percentile draws
on whole stories with seed 5161. A point miss is negative and a
confidence-only miss inconclusive. These are reused open data.

Check archives, independent placement reconstruction, inherited
search positions and causality. Require exact reproduction of F511
Age4 interrupted answers and at least 192 intact Age4 wins before
comparison. Verify local fallback, correct group and apparent age,
no use of suffixes and decision boundaries. Require a fresh replay
and an independent CPU recount of addresses, answers and decisions.
Stop on broken controls. No training or closed exam.
