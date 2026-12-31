# F523 · Does a stronger locator improve the actual reader?

This tests whether the address gains in [F520](../00520-recsa-mining/README.md)
transfer to [F516](../00516-recsa-transferage/README.md)'s reader.
The F520 oracle intersections are already known. On the 384 Gap
stories a supplied address at virtual age 128 solved 297 pairs.
Intersecting those with actual first-choice hits predicts 103, 109
and 127 wins for Base, Random and Hard with Scan, and 88, 83 and 98
with Group. A missed address might still help or hurt. The intact
damage with the new locators is unknown. This is a translation and
safety check on reused evidence, with no new training or closed exam.

## Paired comparison

Keep the exact F516 16K inputs, all 384 stories, both edits, and both
placements. Lead puts the other 15,360 subwords before the two
mentions. Gap puts them in between. Supply the question position.
Use the F441 locator and both F520 terminal continuations.
Replay archived F520 rankings for Gap. Recompute Lead with the same
masked query and key rules. Require both edits to give identical
search inputs. Use only detected mentions at least 512 positions back.
Selection sees no placement, correct address or answer label.

Scan is primary because every locator scores all the same mentions.
Use F444's original beam-eight Group as a separate test of cheaper
search. Report actual comparisons and require the same beam policy and
under 1% difference in total search comparisons within each placement
for the matched Group interpretation. Costs exclude model preparation,
index building and the reader. Choose one group. Run frozen F516 Age4
on both edits, replacing one pooled summary by the eight real keys
and values at q−128 through q−121, preserving total prior. Fall back
to untouched attention inside the exact band. Reuse archived Age4 and
Base controls after validation. Batch four like F516.

## Gates

A strict win requires both edits to favor their own name over the
alternative. Require Hard Scan to gain at least ten net interrupted
wins over **each** of Base Scan and Random Scan with positive paired
95% lower bounds. Require preserving at least 266 of the 295 Age4
intact wins and at least 90% of the Base Scan intact wins by identity.
Use the same tests separately for Group against Group. A point or
safety miss is negative. A bound alone makes it inconclusive.
Use 5,000 paired percentile draws of whole stories, seed 5231.
The thresholds are informed by known Gap intersections. They do
not establish generalization to new stories.

Report exact identities gained and lost, retention of already
preserved intact wins, new hits solved and old hits lost vs the
oracle predictions, wins without hits, full-vocabulary first choices
and both edits first. Count the tree's intersection with the same
locator's scan wins and compare with the F516 80% goal.

## Qualification and verification

Pin F520's two continued locators, F441, F452, F514 and F516 data
and code. Check causal views, eligibility, exact control addresses
and costs on both placements. Qualify the device against archived
Base Lead and F520 Gap retrieval, requiring unchanged first
proposals and at most 1e−5 absolute score drift. Check live F516
reader agreement on a fixed first batch in both placements for
both original searches, including first choices and scores.
Check fallback, hidden answers, strict ties, gains, costs, oracle
intersections, thresholds and confidence. Stop on broken controls.
Require fresh replay of rankings and reader outputs, frozen weights
and an independent CPU audit of placements, rankings, outcomes and
decisions. Report device effects, any new training advantage already
implied by oracle overlap, and the limits of a supplied question time.
