# 00010 — Which pair directions survive conflicting evidence?

**Date** 2026-12-27

## Context

[Column 18](../00018-trace-saturation/README.md) needed presence for shifted timings
and counts for a repetition pattern. Try one learner on both cue families in a single
stream. Test whether it can learn which differences between openings to trust.

## Mechanism

All branches receive credit for their own observed local outcomes exactly as in Column 18.
Compare the raw-count and presence controls with two variants.

- **Direction.** For every pair of distinct textures compare the counts of the two
  possible orders. Code the majority direction as −1 or +1 and equality as 0.
  Use the same nearest-mean decision as the previous experiment.
- **Stable direction.** Give a direction a vote only if its value has always been the
  same nonzero sign within each branch and the two branches have opposite signs.
  Infer this from local sums and visits. Learn from the observed output alone.
  Ties, including no votes, select the older table. No texture names, rule labels,
  phase indicators or role assignments reach the selector.

## Training

Use the same two branches for four five-episode blocks. Teach the short opening for
one rule, then the short opening for its opposite. Continue with repeated openings in
the same rule order. Repeat from scratch reversing the first rule. No stored episodes
return. The local truth tables stay the same throughout. The short cues are AB and BA.
The repeated cues are AAABBA and ABBAAA. These families share a majority direction.
The first rule uses 1, 2, 3, 4, 5 leading neutral tiles and the second uses 1, 2, 1, 2, 1
within each family. There are six neutrals in each lesson. Insert a three-tile distractor
immediately after the first neutral.

In the main stream, the distractor order DEF accompanies XOR and FED accompanies
XNOR except on the fifth lesson of each block, which has the opposite distractor.
In a stress control, keep the distractor perfectly correlated with the answer in
every training example. Everything else stays the same.

## Frozen tests and stopping decision

- Check both families after the first block and after every subsequent lesson. Test
  all 256 eight-tile inputs on both outcomes for each shared timing and distractor.
  Both complete seven-tile answers must be right for joint credit. Report the worst
  result after the second table appears, the first transfer before repeated examples,
  and final scores. Check the first table on its own.
- Use leading, intervening and trailing neutral counts (3,0,3), (1,3,8), (8,11,1)
  and (1,28,1). Put the distractor after the first neutral, between the two cue groups
  or immediately before the last neutral. Try all six permutations at each timing and
  site. Both outcomes get the identical nuisance pattern. For an uninformative control,
  force exactly the same opening for both outcomes. It must give zero joint credit.
- Stop on mutation during evaluation, a failed local oracle or a failed uninformative
  control. No tuning. To pass the main test a learner must reach at least 95% joint
  accuracy on **each family** at every checkpoint after recruitment in both curricula.
  Prefer direction alone if it passes. Report the perfectly confounded stream separately.
