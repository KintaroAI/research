# 00014 · Discover the cue as well as the neighbors

**Date** 2026-12-27

[Column 22](../00022-cue-branches/README.md) supplied a cue parser. A validation
check accepted a partial rule when feedback was shuffled. In [Column 19](../00019-stable-directions/README.md)
a full lesson identified its branch. Can single ambiguous outcomes, presented
in mixed order, identify both the useful order and its two local rules?

## Inputs

Every episode has the same six markers in a new permutation, six visible
independent fair bits and one binary outcome revealed after prediction.
When A precedes B, the target is AND of bits 1 and 2. Otherwise it is NAND of
bits 3 and 4. For the matched negative control replace bit 2 in the target by
an independent hidden bit. During fitting and ranking E/F agrees with A/B
on seven trials out of eight in expectation. Draw uniformly conditional on the
two pair orders. Remove this shortcut completely during validation and testing.

## Learner

Give all 15 temporal pairs the same opportunities. Each directs its examples to
two private banks of the 15 spatial pairs, with symbols and receiver votes as
in Column 22. Use 1,024 mixed scenes for fitting, 256 independent scenes to
choose the spatial winner and rank the temporal candidates, and a separate 512
for validation. Rank by total correctness bits. No branch or task labels.
Resolve ties lexicographically and disclose the count. Also fit a pooled
two-input receiver without any cue and both one-input projections of each
spatial candidate. Report the training-time message count and inference cost.

Validate the chosen split against the pooled prediction and each chosen
direction against both of its one-input projections. Require at least four
extra correct responses over each alternative, using only validation scenes
of that direction for a branch test. Compare with omitting the one-input
check. If a direction fails, decline its pair and fall back to its own
fitted constant. Report any partial rule that would otherwise pass.

## Frozen decision

Use seeds 0 and 1. Exhaust the 720 orders and 64 visible rows, crossing
both values of the hidden bit in the negative control. Use longer blank gaps
than during fitting. Require the real cue, exact spatial winners and perfect
answers for visible rules. Require rejection and 75% accuracy for the
hidden-parent direction, with the intact direction still perfect. Swap only
adjacent A/B and check both predictions when the two answers differ. Include
an interactive viewer showing how the chosen cue and parents matter. Report
the search cost and the remaining designed structure. No more trials or other
rules in this pilot.
