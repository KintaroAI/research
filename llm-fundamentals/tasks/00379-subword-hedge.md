# F391 · Let two views predict together after a passage is accepted

[F383](../00383-subword-finalists/README.md) and
[F386](../00386-subword-confirm/README.md) retain all 32 observed
target costs for the recent text and each retrieved winner. Use
those costs to evaluate probability mixtures on CPU. Freeze the
retrieval and acceptance rules. Earlier hard results on both panels
are known. This is an exploratory reuse of their open predictions.

## The choices

Use Two and its first calibrated threshold (3801), with no change
to either finalist or the picked winner. Use the 3,840 paired trials
from each report. Recover the source present and missing orders from
the archived banks. Each target is revealed only after being predicted.
Price in bits per target subword, separately for each panel and bank.
No fitting, text generation or new reader evaluations.

* **Hard** uses the winner's prefix if accepted, otherwise just the
  suffix. Reproduce the full archived F383 and F386 per-token choices.
* **Half** uses an equal probability mixture of both views when the
  winner is accepted. Leave the rejections alone. This is the primary
  comparison. Average probabilities of each possible next ID before
  scoring. Only the observed ID is needed for its log score.
* **Update** begins at the same half. After each observed subword
  multiply each view's weight by its assigned probability and normalize.
  Each story starts over. A rejected passage stays closed.
* **Soft** uses that same evidence update on every trial, starting
  with 75% weight on an accepted winner and 6.25% on a rejected winner.
  **Always** starts every update at a half, including rejected winners.
* **Quarter** and **ThreeQuarters** are fixed alternatives to Half,
  only on accepted passages. Keep them diagnostic. No selection.

Count the cost of using both views. Per query, price the same prefix
checks and winner scoring as Two. A suffix read needs 127 input
positions, a winner needs 191. Charge both when mixed. Report the
worst per-story excess total bits versus suffix, overall and by
acceptance. Confirm Update and the two all-story updates match
their sequence probability mixture exactly within floating error.
Derive and verify the excess bound from each initial suffix weight.

## Decision

At **both** panels require Half to retain at least 90% of the present
savings of Hard, to remove at least half the missing-source harm and
to cost at most 5% more logical positions. For both savings and harm
comparisons use paired 95% lower bounds above zero on the margins
over these requirements. Resample 3,840 stories 5,000 times per panel
with seed 3911, holding all fitted choices fixed. Include intervals
for Half versus Hard and Update versus Hard on both outcomes.
A point miss is negative, a bound-only miss inconclusive. The harm
requirement is meaningful only with a positive hard cost on both
panels. Verify this before testing mixtures.

Bind reports and input files, confirm each source placement and
reproduce both hard outcomes. Check a normalized toy vocabulary,
arbitrary future disturbances, ties, sequence costs and prior reset.
Replay the report and independently derive every mixed cost and
posterior from prefix likelihoods, positions, rates and uncertainty
on CPU. Stop on setup failure or unequal replay. Allow 20 minutes per
stage subject to the remaining campaign clock. Use no closed data.
