# F263 · Repeatedly merge two spans, then unpack only the root

## Question

Can one shared Transformer recover all descendants of a two-slot
summary without reopening the text? Compare the two verified
continuous [F259](../00259-subword-slots/README.md) models. Start
each from its own 10k checkpoint. One new random seed (2631) for
the additional reader positions and level embeddings, same across
arms. This tests the complete representations, including their
different histories.

## Channel and objective

Leaves remain exactly F259. For each higher level the writer sees
the four continuous vectors of the two consecutive children in
order, then two request rows. Mean combines each child's two
contextual vectors by averaging. Vector takes the two final
request outputs. The decoder gets a two-slot message and four
queries, and predicts the two constituent child pairs. Share all
Transformer layers, final normalization, table and merge queries
across depths and directions. Add trainable level indicators and
four new expansion positions. Normalize every outgoing vector,
round to FP16 on every edge, scale to length 0.32 on re-entry.
Use no other source path. Depth zero is eight tokens, then
16, 32 and 64. Every root carries 1,024 bytes. Keep the larger
payload visible next to the much shorter list of source IDs.

Train all layers at once. Average the four text cross-entropies
from complete unrolls starting at clean messages at each depth.
Add half the average one-step cosine distance of expanded children
from the detached actual children. Do not supply child targets
during free expansion. Train in groups of 32 independent contiguous
64-ID blocks. Sample uniform starts with replacement from F257
training IDs (seed 2631). Same 4090 as F258, shared AdamW settings,
peak 0.00025, warmup 1k, cosine decay to a tenth over 30k steps.

## Measurement

At 0, 500, 2k, 5k, 10k, 20k and 30k steps, evaluate clean and
shuffled messages on 256 fixed validation blocks, stride 384.
Stop at 10k if both the 5k and 10k checks show less than a ten
point intact advantage at 16 tokens, or under 80% correct on
eight. Stop on nonfinite values. No checkpoint selection.

At termination use 2,048 disjoint report blocks, stride 768.
Evaluate all subtrees from each starting depth, with separate
source-free decodes from their serialized messages. Measure
correct tokens, bits per token, exact spans, complete eight-ID
leaves and losses from replacing both slots or either slot
individually with a donor half the panel away. At each expansion
measure cosine with the true children and mean accuracy of
matching left versus right by cosine against both choices. Ties
get half. Compare clean one-hop expansions and the same depth
after descent from the 64-ID root. Include at least four fixed
examples. This is a source recovery test. It does not by itself
establish meaning, causality across the unseen future or compact
storage.

## Decision and controls

A qualifying arm must recover at least 98% of tokens at eight,
90% at 16, 75% at 32 and 50% at 64, and lose at least 30 points
on whole-message replacement at every depth. Compare Mean and
Vector descriptively. Any qualifying arm supports this screen.
Track whole spans separately even if token targets are met.

Test ordered children with an exact split control and a damaged
control. Verify initial leaf behavior on fixed F259 cases. Perturb
later leaves and require earlier disjoint messages to be identical.
Erase source buffers, decode from saved bytes, check that swapping
messages swaps outputs, and test every edge for FP16 round trips and
gradient flow. Check changing inputs, a zero and positive rate and
fresh moments. Require a fresh reload and identical greedy choices,
costs within 1e−5 bits, and an independent schedule and decision
recount. Block on a prerequisite failure, scoring disagreement or
a command over 70 minutes.
