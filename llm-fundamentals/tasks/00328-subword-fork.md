# F340 · Can separate projections resolve the copy and prediction tradeoff?

**30 December 2026 · one training stream · open controls only**

[F332](../00332-subword-align/README.md) taught one head to rank nearby
text and anticipate the other half of a sentence. Its forecast improved
but search fell from 22.53% and 25.39% to 18.36% and 21.61%. Does the
loss come from both tasks using exactly the same 128 coordinates?

## Intervention

Repeat Mixed, changing just the sharing of parameters. Use the same 3090,
F314 Eight tree, 8,192 updates, batch order, paired and perturbed spans,
learning rate schedule, initialization, clipping and EMA. No extra token
inputs, no teacher labels and no change to the stored message. Keep one
copying tree for reconstruction, search and forecasting.

* **Fork** duplicates the 512 → 256 → 128 projection with identical
  starting weights. One head drives the 64-way symmetric contrast loss
  weighted by 0.1. The other feeds the same direction-conditioned
  predictor as Mixed. Both teach the common tree.
* **Detach** also stops the forecast gradient before the second projection
  reaches the tree. Keep overall gradient clipping, optimizer and teacher
  trajectory rule. Shared clipping can still change the effective step.

Use the frozen F332 data and saved Mixed, Paired and Unpaired and F327
Copy and Sibling. Recompute the saved Mixed and Paired scores as a
precondition. Charge the added weights. Check identical starting outputs,
gradient paths for each objective, zero and positive rate updates,
teacher dynamics and matched first losses.

## Decide before scoring

The primary question is whether Fork recovers the lost search performance
while keeping the high recognition of the hidden partner.

1. Both F313 and F328 require higher eight-way word group search than Mixed
   with paired 95% lower bounds above zero. Accept at most a two point
   drop on each relative to Paired, also on joint success reading all
   16 IDs of the chosen passage.
2. Hidden neighbor recognition may fall at most two points below Mixed
   and must exceed Sibling with a positive paired lower bound.
3. Exact current 64-ID recovery must be at least 85% and no more than two
   points below Paired. Check the largest repeated key stays at most 5%.

Point misses are negative. Interval misses alone are inconclusive. Use
5,000 draws on complete galleries stratified by direction for search and
complete 64-ID records for forecast. Recheck all F332 absolute gates and
report those separately. Score Detach as a diagnostic under identical
rules. Do not select between arms or checkpoints. Include pooled neighbors,
old byte compatibility, computational costs and empirical limits on
interpretation.

Use F332's admission and stop logic, including stopping at 4,096 if
validation token recovery is under 90% at both 2,048 and 4,096. Reject
early stops. Stop on failed controls, nonfinite values, or 90 minutes
per stage. Verify by replay from saved weights with an independent CPU
recount. Do not touch closed material.
