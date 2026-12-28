# 00037 · When do different groupings matter?

**27 December 2026** · [C46](../00046-split-effects/README.md) · [C45](../00045-matched-moves/README.md)

Both `BA BA AB` and `BAB AAB` express the same moves. A learner
may use either. The generator used the first, and only the first
uses its original four words. Does taking the strongest split for
each group count help when we need to edit a specific part later?

## One change

Freeze C44 Infer after 1,278 trials on each of seeds 0 and 1. CPU.
Keep the learned operations, map, boundaries of each input, all
twelve spellings of length two or three, counts five through seven
and probabilities within length. For each count compute both the
mean probability product across length patterns (C44) and the maximum
product. Pick the count with the greater score under each rule and
keep its best split. Use shared draws from Random(4620+seed), two per
raw string in lexical order. No labels, other inputs, prior exposure
flags, cue, location or outcome enter the choice. No updates.

## Separate new evidence and diagnostics

Enumerate the entire C44 domain of 14 and 15 moves with five, six or
seven original calls. Count support before scoring. Use strings absent
from **both** seeds' training, C44 frozen probes and C45 as the primary
comparison. Report unsupported cases. Separately show strings seen
only by the other seed, C45, C44 probes (including repeats of training)
and remaining training strings. Count each string once per seed in
this census. Also reproduce the original C44 and C45 requests at their
original indices, including repeated probes, as diagnostics. Check all
five previously missed parses and any new failures. No claims of fresh
evidence from reusing those examples.

## Primary test and controls

Every path must reproduce the input and the identical whole-board
effect. Treat a difference from the generator as a diagnostic. After
choosing, apply each of six learned operations at each valid original
group index with its supplied width. Compare the entire resulting
position map for all 36 starting positions to the simulator. Accept
every equivalent result. Distinguish the same raw interval, a different
interval with the same effect, a different effect and a missing interval.
Check the learned operation itself against its intended effect. Report
when every request on a string works, and paired gains and losses per
seed, input length and original count. Keep missing requests in the
denominator. These tests depend on the convention for indexing groups.

Prefer Best over Mean on fresh evidence only if it fixes some whole-map
requests on each seed without breaking any, across supported cases.
Apply the same criterion in reverse. A tie, mixed seeds or tradeoff is
inconclusive for adoption. Report gains on the five known disagreements
separately. Stop for source drift, changed state, different raw effects,
leakage, failure to reproduce prior Mean decisions or disagreement with
independent enumeration. Stop after the frozen comparison and audit.
No new training, tuning or closed exam.
