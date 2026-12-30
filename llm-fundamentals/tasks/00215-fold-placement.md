# F227 · Does age-based attention still work after a long prefix?

The [F223](../00223-fold-front/README.md) names occurred in the first
2,048 positions. Keep both frozen F157 readers and the same Dense,
Fold64, Front64 and Fold128 settings. Move both mentions by 6,144
bytes using the exact [F217](../00217-prompt-shift/README.md) inputs.
A fixed rule must work for both gaps. No new training, closed exam,
query-time cue or information about name locations. The hypothesis is
that the larger budget preserves both medium and far pairs on late
placements. The null is that a larger pool of irrelevant tokens
damages access to the old mention.

## Test and decision

Use native 8,192-byte causal inputs and FP32, seeds 1461 and 1462.
Each of 128 stories per gap supplies two versions of the earlier
spelling and two complete candidate continuations per version.
Score each byte from the preceding logits. Require strictly correct
complete spelling preferences for **both** versions of a pair.
Check 256–511 and 640+ intervening bytes separately. Each reader
passes a gap only with at least 80% of Dense's paired count on
each start at the same placement. Decide the primary Fold128
result by requiring both gaps. A miss is negative. Give the same
checks separately for the two lower-budget controls. Use no
selection by gap. Report the paired gains and losses against
Dense and the earlier placement, correct spelling cost in bits
and 95% paired intervals from 5,000 whole-story bootstrap draws
per gap using NumPy seed 227. Intervals are descriptive. Include
the subgroups with and without a prior matching candidate in
the added prefix. Reused development stories limit generality.

## Time and storage

Time on one otherwise idle 4090 with F223's frozen 8K ordinary
report passages (rows 256–287). Use Dense, Fold64, Front64 and
Fold128, the reverse, a half rotation and its reverse. Clear the
layout cache and warm one batch per reader and order. Synchronize
before and after 16 forwards of two passages, including packing,
averaging and logits. Use the median of four Dense/reader ratios
and peak allocated MiB with resident weights, inputs and layouts.
Exclude setup, I/O and scoring. This measures batched prefill.
Report the F223 speed floor of 1.25× separately from recall.
Also count actual allocated attention rectangles.

## Before starting and after

Pin F223 and F217 verified data, original fixtures, code and
checkpoints. Reproduce F223 early name preferences and complete
scores within 1e-6 for all four arms for each start at the original
length. Verify both F217 Dense late scores and preferences and
require 80 Dense pairs for each gap and start. Verify the actual
8K inputs and construction, including all four prompts per story.
Check causal edits in the late pilot, preserving earlier logits
within 1e-5 while changing later ones by at least 0.001. Compare
pilot likelihoods against independent scoring. Check every age band
and weight, and reconstruct a late query directly in FP64 in
layers one and four at each budget within 0.001. Require equal
cost for Fold64 and Front64. Tie scores must fail the paired test.

Stop on a failed prerequisite or nonfinite scores. Treat runtime
over six minutes per command or an audit disagreement as inconclusive.
Recheck all late scores independently from reloaded weights and
audit the final counts, costs, timing ratios and decisions on CPU.
