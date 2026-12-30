# F259 · Eight subwords into two slots

## Question and scope

Can two learned requests retain more detail than two contextual
means? Can two hard 12-bit IDs preserve useful detail without
collapsing? Use the verified [F257](../00257-subword-corpus/README.md)
text IDs. Start from random weights to isolate reconstruction. The
[F258](../00258-subword-dense/README.md) language run is independent.

## Channels

Share one causal Transformer between writing and reading inside
each arm. Use the F258 architecture with trainable reader positions.
Copy the same seed 2591 initialization in each arm. Write eight
text IDs followed by the two learned request rows. Read only
two messages and eight learned position queries. A single hidden
state predicts each text ID through the tied text slice. No source
residuals, preceding answers, story positions or outside context.
All writer outputs are unit vectors before transmission. On entry
scale each unit vector to length 0.32. Use the same scale and
eight outputs in every arm.

* Mean transmits normalized averages of contextual text states 1–4
  and 5–8. Their causal computation preserves some order.
* Vector transmits the final two normalized request states.
* Hard transmits the nearest of 4,096 unit table rows for each
  request by FP32 dot product. Decode the actual IDs. In training,
  send the exact selected row, using a straight-through gradient
  to the writer. Train code rows with mean squared Euclidean
  distance to detached requests. Add 0.25 times the analogous
  commitment term to the writer. No entropy target or replacement.

Both floating channels use FP16 on the wire, including during
training. Compare 1,024 bytes with three packed bytes per Hard
pair, and sixteen bytes of source IDs. Exclude common parameters.
Fewer positions do not imply byte compression.

## Training and checks

Use 10,000 updates per arm on the 3090. Batch 256, each an
independently chosen start with eight contiguous training IDs
(seed 2591). Same order, length and initialization. Mean text
cross entropy plus any code loss. F258 AdamW, clipping, BF16 and
schedule with warmup 400 and peak 0.0005. Evaluate 2,048 fixed
validation spans at 0, 500, 2k, 5k and 10k. Stop an arm after
2k and 5k both show over 95% mass on a single pair and less than
one percentage point accuracy loss replacing the entire message.
Use its last checkpoint and label the shorter exposure. Stop for
nonfinite values. No checkpoint selection.

Require exact known-message serialization, deterministic isolated
decoding after erasing the source, collision-free identity path
for the source, exercised corruption checks, nonzero writer and
reader gradients and updates with variable inputs and rates. Check
the Hard forward against the identified code and gradients into
codes and requests. Check earlier contextual states for future
leaks. Rebuild from the saved weights in a fresh process and
decode saved payloads without source access. Require identical
choices, losses within 1e−5 bits and independent CPU counts.
Setup, verification or 30-minute command failures block claims.

## Decision

On 16,384 fixed disjoint report spans record bits per token, top
choice accuracy, each position and exact span recovery. Replace the
pair with one half a panel away, replace each slot separately and
reverse the two slots. Count unique pairs, top share, entropy,
per-slot effective rank (participation ratio), per-slot symbol
usage, occupied Hard entries, within-sample collision ceiling on
exact recovery. Distinguish identical inputs from collisions.

Qualify a useful channel at +10 points of token accuracy over
whole-pair replacement. Require both slots to lose at least two
points separately to call both useful. Prefer Vector over Mean
only with at least two points extra accuracy. Call an arm
collapsed at over 95% single-pair mass. Success for the primary
test requires Vector useful with both slots, and Hard useful and
uncollapsed. Report failures separately. These are open descriptive
screens on one initialization, with no claim about semantics yet.
