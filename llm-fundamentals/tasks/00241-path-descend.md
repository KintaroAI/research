# F253 · Can we limit search to descendants after the first round?

In [F250](../00250-path-order/README.md), a broad first
round and seven subsequent rounds recovered 199 and 204 of
256 hidden names when starting from eightfold coarser keys.
After choosing the first 32 groups, this policy opened about
32 different original groups in total per head. Test two
smaller search queues. Neither uses a full ranking array of
earlier candidates after the first round.

## Three ways to keep track of candidates

Keep the same frozen F157 readers, two starts in FP32 on the
RTX 3090, F242's 256 paired cases and eight pilots, F246's
initial resolutions of 8× and 16×, and F250's highest-score
rule. Keep the four exact previous blocks in layer four and
the same earlier three Recent layers. These are open probes.
Use only scored queries in layer four. Give all three policies
the same 32, 32, 16, 16, 8, 8, 8, 8 split limits. Children
receive unweighted dot products for ranking. Every remaining
entry votes in the final softmax with its log multiplicity.

* **Broad** is the F250 reference. All unexpanded means can
  compete in every round.
* **Family** ranks only the pooled remote portion initially.
  Open the top 32 and thereafter rank only unsplit means
  descended from those 32. All other initial entries still
  contribute to the final answer. Keep the complete frontier
  in the selected subtrees and spend all 128 splits.
* **Wave** uses the same first selection but only ranks
  children created by the immediately previous round. If
  fewer pooled candidates remain than its budget, split all
  that remain and leave the unused budget unspent. Every
  unselected entry still votes. Count actual usage and padding.

Both new queues must read each original remote score at most
once for ranking and then keep only descendants in play.
Count padded ranking inputs directly from the size of the
tensor passed to top-k on every round, separately from actual
key dots, padded dots and output voting slots. Do not change
the causal order or look up earlier mentions when routing.

## Decision and checks

The primary question is whether Family can reproduce the
behavior of Broad while presenting at most 20% as many padded
scores to ranking. Require on **both starts and both widths**

1. Identical split counts and neither more active key dots nor
   more padded key dots than Broad.
2. At most 20% as many padded ranking inputs. For these prompt
   lengths the proposed queue has at most 96 initial candidates
   and at most 152 by the last round, compared with F250's
   repeated scans of roughly 800 slots.
3. At most two paired decisions changed out of 256, no more
   than 0.01 extra bits per matching spelling and at least
   163 and 165 total paired wins. Two cases allow under 1%
   disagreement. The bit margin is below the cost of one
   extra bit on 1% of examples.

Any miss is a negative result on the joint test. For Wave
report the same checks as diagnostics, allowing unused splits.
Evaluate mean matching spelling cost, wins, gains and losses
against Broad, with 5,000 paired whole-story bootstrap samples
using seed 253. Report the fraction of budgets exhausted.
No runtime claim. Only the two coarsest widths are in scope.

Before comparison check [these limits](00241-path-descend.json),
including reproducing F250 Broad and independently summing
the original key intervals in FP64 on pilot queries. Run
causal edits and a visible-byte control. Recompute scores from
reloaded weights with independent CPU FP64 reductions within
0.000001 bits. Recount coverage and the decision independently.
Stop for failed gates, verification disagreement, nonfinite
outputs or a command exceeding ten minutes. No training or
closed exam.
