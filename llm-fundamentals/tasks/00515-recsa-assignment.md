# F527 · Which part of learned trust earns its keep?

[F524](../00524-recsa-utility/README.md) trained a small attention
network to mix Recent with two earlier passages. It gave older text
more weight than the source classifier and beat Soft. Did choosing
the amount of trust separately for each question matter? Would a
linear score be enough?

## Keep the observed forecasts and candidate ranking fixed

Reuse F524's frozen forecasts and Utility weights. Fit only on the
3,840 F376 stories, both source conditions. Test on F386 with 3,840
different stories. Use F478's 3,072 questions as a descriptive
transfer test. Reconstruct the initial priors from terminal parameters
before using evaluation prices. Keep the visible text and candidates
unchanged. Use only the archived open data.

Test both budgets. **Three** uses Recent and two candidates.
**Two** uses Recent and gives the entire older mass to the candidate
with the larger initial weight. Always keep at least .25 on Recent.
All methods issue a prediction before multiplying the weights by the
likelihood of that subword and normalizing. Reset at each trial.

* **Utility** reproduces F524's Utility and One at these budgets.
* **Fixed** preserves Utility's preferred candidate. Fit a constant
  weight on Recent, the preferred candidate and the runner-up to
  maximize the training continuation likelihood. Require the preferred
  weight at least as large as the other. Refit for Two with the
  runner-up weight zero. Check optimality over all feasible vertices
  using the directional derivatives of this concave objective.
* **Reassign** exchanges whole sets of sorted starting weights between
  paired questions. Give the higher old weight to the recipient's own
  preferred passage. Use a uniform permutation to form disjoint pairs
  inside each source bank and original shard, seed 5271. Swap the same
  two stories in both availability conditions. This evaluator-only
  control preserves the exact distribution within each condition.
* **Mass** exchanges just the total trust in the two older records,
  preserving each recipient's split. It equals Reassign under Two.
* **Price** chooses the passage with lower total visible cost from
  F391. Fit its own optimal constants. It needs no learned scorer.
* **Linear** replaces attention by a shared affine projection of all
  42 standardized features per candidate. Keep the softmax, floor,
  Utility objective, initialization seed, 600 training batches and
  optimizer settings. Collapse after fitting for Two as for Utility.

## Checks and decisions

Verify the source hashes, document separation and paired supports,
reproduce the two archived Utility decisions and costs and require
.02 bits of gain on the supplied passage in each panel. Test the
constant solver on known interior and boundary optima. Check ranking,
exchange, no same-story donations, exact mass assignments, causal
weight updates, matched order, gradients, reversed candidates and
decision limits. Stop on any failed prerequisite or nonfinite step.
Store fitted constants, training trace, weights and per-story outcomes.
Retrain and independently recalculate predictions and decisions on CPU.

For each budget separately require positive balanced savings for
Utility over **both Fixed and Reassign**, with lower 95% bounds
above zero. Average the present and missing trials equally.
Also require Utility's missing cost against Recent to stay below
.005 bits per predicted subword including the upper bound, as in
F524. Report the Mass comparison separately. A point miss is negative.
Uncertainty alone is inconclusive.

Test Linear as a replacement at each budget. Require at least 95%
of Utility's savings against Recent on both the balanced and present
measures, with positive lower bounds on both differences from the
95% floor. Require the same missing-cost limit. The goal is retention
of most predictive value with a much smaller scorer. Report reader
positions separately. Use 5,000 paired percentile bootstrap draws
of whole donor pairs within each origin bank and shard, with both
support conditions together, seed 5272. The budgets share trials.
Only F386 sets the primary decisions. Report transfer, first-token
savings, harms, rankings and assignment effects descriptively.
No end-to-end timing claim or closed exam.
