# F450 · When is looking back worth it?

[F448](../00448-recsa-accept/README.md) trusted the unmodified context
on observed suffix fit. That systematically penalized the splice.
Try comparing how well near and far words match the question in the same
retrieval space. Change only the mixing rule. Keep F445's recent and
copied predictions, F441 inputs and frozen weights and F448 controls.

## Compare content

Use all 128 F431 pairs at 4K and 16K with both filler placements.
At the final query, use the same masked 32-token query and 48-token
mention key as F441. Add a recent search over candidate mentions
between 56 and 511 positions before the last visible token inclusive.
At 56 the last following token precedes the query. The two answer edits
must give identical masked keys and queries. Consider only words already
completed in the prefix. No use of either answer ID, placement, true
mention position, predicted answer or observed suffix cost to choose
a gate. No training. Search the entire eligible set here.

Compare the best cosine similarity in the remote set to the best among
recent mentions. Use the locator's original contrastive temperature .07.
If recent is empty use Copy. On nonempty sets use these policies.

* **Local** uses Recent if its best score matches or exceeds the remote
  score. Otherwise read Copy. This is primary and needs one reader pass.
* **Relative** weights Copy by sigmoid((remote − recent) / .07) in
  probability space. Requires both reads.
* **Shift** rotates Local decisions by 64 stories within placement
  and length. This preserves the number of retrievals on each panel
  while destroying the connection to the particular story.

Report raw choices by panel, including the count of empty near sets and
whether a recent eligible mention exists at the original position.
A placement label can only be used for analysis. Compare the earlier
Equal, Recent, Copy and Wrong scores. Costs include all key embeddings
and comparisons even when the gate chooses Recent.

## Decisions

Use the F448 goal for safety. Retain at least 90% of Recent's intact
wins and Copy's interrupted wins at both lengths. At 4K require ten
or more extra intact wins over Copy and ten more interrupted wins over
F448 WrongEqual with positive paired lower bounds. For actual added
value require five more combined intact and interrupted wins at 4K
than **both** Equal and Shift with positive lower 95% bounds for
both. Evaluate Local and Relative under these same rules. Report 16K
comparisons too. Negative on point miss, inconclusive on bound alone.
Use the same 5,000 draws and seed 4412 over paired stories as F448.
This is a development diagnostic. Reserve other story layouts to
check transfer separately.

Before admission bind source digests and code, reconstruct remote
rankings exactly, confirm recent masks, disjointness, boundaries,
and invariance to both edited and hidden words. Check degenerate
decisions and forecasts with synthetic data. Stop on any mismatch,
nonfinite score, replay error or timeout. Save candidate addresses,
scores, forecasts and gates. Verify all outputs again in a fresh
process. Recompute rankings and verdicts on CPU.
