# F308 · When is looking down the other branch worth the work?

[F307](../00307-subword-descent/README.md) packed four animal
snippets into one 64-ID root. With F289 Both, choosing a half
early cost 6.15 percentage points of family accuracy. Does the
local score gap tell us which second branches are worth opening?
Reuse F307's verified packets only. Keep the closed exam sealed.

## Adaptive expansion

Simulate a search for each 16-ID query in each of the 24 orders.
Center and compare both predicted half keys with the query as
before. Pick the best half and score its two children. At a stop
return the better of those two children. On continuation open the
other two children and rank all four together. Keep F307's 1e−9
tie rule. On a first-hop tie always open both. At the decision
point the rule cannot inspect the unopened children's scores,
text, positions, votes, error or true identity.

Which signals trigger a second read?

1. **Half gap** (primary). The top two 32-ID scores are close.
2. **Child gap**. The two child scores within the first chosen
   branch are close.
3. **Low best**. The higher score among those two children is low.
4. **High rival**. The unchosen 32-ID node scored highly.

Calibrate each trigger without labels on 14 galleries (zero-based
index divisible by three). Set a frozen threshold at the empirical
median of the scalar score. Orient all four measures so lower
means reopen. Also test 25% and 75% quantiles. Use NumPy linear
quantiles and include threshold equality. Evaluate the other 28
galleries, keeping all orders, directions and queries from one
gallery together. Report the realized proportion that opened
twice. These are reused open examples. No threshold search.

## Equal-work baselines

For observed reopen fraction r compare to a lottery that opens
both with probability r, otherwise using F307 Greedy. Also match
the exact rate separately inside every gallery. Report the
expected outcome of each lottery. Give the always-open and
always-stop points as well as a diagnostic that knows which
queries will gain or lose the most from reopening, at the same
count as the gate. Use separate hindsight rankings for address
and joint exact return. Report rescues and losses, including
fractional votes. Reopening can take a correct answer away.

The potential savings are on expansion calls only. From a stored
root, always opening all candidates requires one expansion of the
root and two expansions of 32-ID nodes. A gate uses one plus
1+r. It scores 4+2r nodes against four for unconditional full
opening, since full opening need not score the two half nodes.
Both need to read the selected 16-ID node for detail. This frozen
analysis uses simulated budgets and cannot show latency savings.

## Decision and checks

On F289 Both, require the median Half gap policy to use no more
than 55% second openings. Require positive lower bounds versus the
global lottery on address and joint return, and paired lower bounds
above −5 percentage points versus always opening on both. Report
the same tests on the other rules, rates and Mean as diagnostics.
Report F284 Next for address only since its F303 and F307 reader
did not return any full snippets. Keep the chosen primary even
if a secondary scores higher.

Use 5,000 paired bootstrap draws of the 28 evaluation galleries
within the two orientations, seed 3081. Average the 24 orders
and eight queries inside each gallery first. Recompute the global
lottery probability on each resample. Keep calibration fixed.
Report descriptive optimism bounds for the hindsight policies.

Check F307 artifacts and hashes, reproduce full and early accuracy
and text scores for all three arms in each gallery, verify known
ties, improvements and reversals, alter all unobserved scores
without moving a gate, and check the two splits and thresholds.
Save raw masks, scores and decisions for independent CPU recount.
Require full replay. Stop for a failed check or a command over ten
minutes. No fitting, new stories or GPU inference.
