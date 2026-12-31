# F475 · Give a retrieved passage one vote

[F470](../00470-recsa-strength/README.md) learned when to accept
a second distribution. Moving many wrong names at once may be
costly. What happens if a retrieved mention proposes just its
own name? Preserve the total probability of all 404 eligible IDs
and do not touch other words. Keep the original typed distribution
as a matched alternative.

## One recommendation

Use the same selected ID at the center of the visible passage used
by Copy in F465. Where the vocabulary has different forms for
leading whitespace, use the training lexicon's canonical form with
one leading space. If there is no candidate the weight is zero.
Keep the regular recent model. Let its mass on eligible words be m.
The remote suggestion assigns m to the single nominated ID and
zero to all other eligible IDs. Outside the eligible set, keep the
recent distribution exactly. Compare with the retrieved conditional
distribution rescaled to m as in F465.

Compute a weight u between zero and .9 using a sigmoid network.
Blend Recent with the suggestion using that weight. In particular
there is no minimum weight and no hard dependence on the previous
Relative weight. This allows nominations even for weak evidence
and abstention even for strong evidence. Harm at any one position
cannot exceed log2(10) bits at fixed history.

## A matched comparison

Use the F465 12,288 examples, fixed locator, forecasts, training
schedule, 10% prior, seed and initialization for the common
features. Standardize from training only. Train on log probability
of the actual answer. Change the suggestion and the available
evidence independently in a two by two test.

* **Vote** is primary. Use the single ID. Add the conditional log
  probabilities of that ID under Recent and Copy, whether it matches
  each eligible favorite, and whether it occurs in each of the last
  32, previous 480 and previous 512 visible IDs of the unedited
  recent view. Use canonical forms for spelling matches. Initialize
  all seven new input weights to zero.
* **Broad** has the same features and uses Copy's distribution.
* **Single** and **Whole** use just the base F465 features, with
  the individual or distributed suggestion respectively.

The model never receives endpoint, gap, panel or question labels,
target or identity indices. For an independent check shift the
weights by half the panel as in F465. Keep nominations fixed.
Measure how often the nomination agrees with the actual answer as a
diagnostic after scoring. Report support in both held placements.
Do not select a subset of questions. All 15,360 ordinary decisions
and both edits of all 384 questions at all four placements count.

## Decision

Reuse F465 gates, scoring and grouping unchanged. Require 90% of
the stronger view's paired count in all placements and gains of
at least 20 top-one and .25 bits after a 4K interruption with
positive paired lower bounds. Require 95% upper bounds for costs
of .002 overall, .05 on eligible ordinary targets and .05 on
intact 4K targets. Personalization separately requires .005
eligible savings over shifting with a positive lower bound. Point
misses are negative, interval-only misses are inconclusive.
Use 5,000 draws with the same seeds as F462. The open tests have
already informed prior experiments. Confirm any success elsewhere.

Require valid archived examples, normalized probabilities including
ties and missing suggestions, agreement of visible inputs and
nominations, shared initial gates, registered training updates,
fresh process replay and independent CPU reconstruction of
nominations, all ranks and decisions. Stop for a failed setup,
nonfinite values or any guard on causal access or normalization.
