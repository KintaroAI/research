# F169 · Is the group too narrow, or do partners change too often?

**29 December 2026** · [F165](../00165-channel-cost/README.md) · [F166](../00166-channel-stories/README.md) · [F167](../00167-channel-budget/README.md)

On the first F166 start, doubling residual width from 1,024 to
2,048 changed Cycle by only 0.004 bits per byte. Dense gained 0.033.
Wider readers have many more groups, yet a channel still mixes
with just 128 inputs per stage. Test that bottleneck with ordinary
full causal context. Registration follows the first Cycle and Dense
scores and precedes every wider-group fit.

## Two changes with separate controls

1. **Cycle256** doubles local fan-in. Pair 128-channel bundles
   instead of 64. Advance the bit after every map as in Cycle.
   Compare with both F166 Cycle and same-width Dense. This changes
   parameter count. At width 1,024 a useful control is Butterfly,
   which has exactly the same number of weights. Check the narrower
   F167 Dense as well.
2. **Layer256** uses the identical initial weights as Cycle256.
   Advance the bit once per whole layer, keeping each pair together
   across QKV, output, expansion and contraction. This isolates the
   changing neighborhood schedule at a fixed parameter budget.
   It generalizes the between-layer grouping in F143. Both use one
   packed product per map with the same canonical order and kernel.
   No extra fusion in either.

Keep 64-wide heads and full causal attention. The pairing schedule
has log₂(D/128) bits. Direct access reaches every input bundle in
three or four stages for Cycle256 and three or four layers for
Layer256 in these shapes. LayerNorm and vocabulary are shared.
At fixed group size and depth each map costs O(D). Requiring full
reach for unlimited widths would require more stages.

## Method

Use the F166 training and verification pipeline on the original GPU
for each width. Four layers. Paired starts 1461 and 1462, 20k
updates of 4 × 512, 40,960,000 targets without replacement per fit,
identical AdamW and rate vectors. Use the same validation times,
report on the first 1,048,576 untouched-by-training open report
targets and record speed. Run Cycle256 then Layer256 for the first
start. Reverse for the second. Keep all F166 stopping conditions
including the 6k bigram check. No closed tasks.

Before admitting either, require matched F166 inputs and reader code,
known-score tests and same-batch improvement. Verify explicit FP64
logits and direct bundle dependencies, detect wrong schedules,
check gradients at smaller widths. Bound future effects, normalization
and full update parity as in F166. Verify matching Cycle256 and
Layer256 starts at both seeds. Recheck final weights by a separate
direct computation and independently rescore each validation and
report endpoint with F166 tolerances. No inference about the effect
of grouping from single-seed results.

## Decisions

Primary question at width **1,024**. Does Cycle256 reduce the gap
between Cycle and Dense by at least half on both starts? This would
recover about 0.057 bits per byte at the observed start, a little
over F166's entire tolerance. Require positive original gaps on
both starts. Report the original +0.05 Dense tolerance separately,
and whether Cycle256 beats Butterfly on ordinary loss at equal
parameter count. For a useful effect from changing partners once
per layer require at least 0.01 bits per byte improvement over
Cycle256 on both starts, as for the wiring contrast in F166.
Apply the same rules descriptively at 2,048. A split decision is
inconclusive. Always give the cost in seconds. A slower fit can
recover quality while losing the practical advantage.

Limit main training to 24 minutes per GPU. Only launch if the inputs
are ready and the two-hour session leaves at least 29 minutes for
training, verification and publication. Otherwise defer explicitly.
