# 00057 · Can a single vote reveal an XOR partner?

**28 December 2026** · [C66](../00066-single-partner/README.md) · [C65](../00065-parity-links/README.md)

With fair inputs and eight exact copies during discovery, Adjusted in
C65 found ten of sixteen pairs. The external rhythm was absent, but
an operand's partner voted twice in the majority defining activity.
Does one vote still give a useful shortlist at two pair checks?

## Matched comparison

Keep C65's XOR, layouts, independent draws, clean reports, times and
two-check Reserve learner. Use 6501 and 6502, then fresh 6601 and
6602. Draw all inputs at rate 1/2 throughout. Eight receivers predict
the XOR of neighboring originals on an unseen ring.

- **Independent** is primary. All 24 senders draw independently
  from the first scene. The former copy positions are unrelated bits.
- **Aligned** replays C65 Fair. Copy positions take their originals'
  values through 384 and then draw independently. Reproduce both earlier
  cases exactly. Verify identical original values, labels and final 256
  scenes in each pair of runs. This changes both the majority and the
  competing pairs during training.
- **Hidden** keeps Independent's senders and uses a separate inaccessible
  ring for targets. Check for accidental wins and substitution effects.

Predict from the leading pair's four votes before receiving the
correctness bit. A tied or unseen entry predicts zero. Update only the
leader and challenger. For scenes 1–128 rank senders against recovered
reports by sample size times absolute covariance. **Adjusted** sums
scores within activity groups defined by a majority of the other 23
senders. **Lag** uses the previous scene's majority of all 24, starting
low. **Raw** pools scenes. Keep the top four senders and the votes of
their six pairs. Ties favor low IDs. Include random **Fixed**, degree
preserving **Shuffled** from Adjusted, unrestricted **Open** and
**Wide**, which skips sorting and pays 28 checks per receiver through
128. Each receiver always answers. No learner sees the layout, target
rule, ring or test answers.

## Why one vote could matter

For candidate A and target A XOR B, only a tie among the 22 other
independent bits makes B pivotal. Its probability is
q = binom(22,11)/2^22. A is independent of the grouping. Conditional
covariance equals (1−2P(B=1 given group))/4, so the population
Adjusted score on a scale of 128 is 32q. An unrelated sender has
zero population covariance. The observed absolute scores have a
positive noise floor.

Independently calculate these population scores. As a scale check
only, let g be +1 for high and −1 for low. The signed contrast using
fixed fair means sums g(2B−1)/4 over 128 scenes. Each summand is
+1/4 when B determines the majority, otherwise ±1/4 with equal
probability. Its sum has mean 32q and standard deviation
sqrt(128(1−q²))/4. It is not the learner's estimate.

For each Independent operand record its rank, the number of pivotal
scenes, and the measured Adjusted score. Recompute the score on these
same scenes leaving the partner out too, then with two partner votes
by replacing the partner's former copy with its current value. Use
strict majorities. These are evaluator diagnostics only. Compare
operand and unrelated scores, intact pairs and actual forecasts.

## Decisions fixed before the run

The main test freezes the learner after 640 and scores 256 fresh
independent fair scenes, 2,048 predictions per seed. Also freeze at
128, 256 and 384. Report errors during discovery, practice (129–384),
late live predictions (385–640) and lifetime. Measure strict votes
on matched live trials, flags and hypothetical majority substitutions.
Count retained originals, time since wiring to a lasting exact XOR
on the original pair, failures to settle, sender counts, pair checks
and CPU. No new switch occurs at 385 in Independent.

1. Reuse C65's adoption criterion. Adjusted must keep both originals on
   at least six of eight lists and more than Raw per seed, with fewer
   errors than Raw on late live, common strict and final fair answers
   in every seed. Report each other comparison separately.
2. Call a weaker benefit directional only if in **each** seed pair
   (earlier, fresh) Adjusted keeps more pairs and wins all three
   aggregate error comparisons against both Raw and Lag. Check for
   the same predictive advantage on hidden targets. If it recurs
   in both hidden blocks leave the explanation open.
3. Expect smaller mean operand scores in Independent than Aligned
   and fewer intact Adjusted lists in each block. Check whether
   removing B lowers the mean and doubling B raises it on the very
   same Independent discovery scenes. Mixed signs leave the empirical
   contribution of multiplicity unresolved.

Stop on input drift or a failed audit. Use CPU and open probes only.
Require an independent reconstruction of all ballots and forecasts,
then a byte-identical repeat of evidence, summary and offline viewer.
No additional seeds, retuning or longer runs.
