# F250 · Spend the same number of splits early or late

[F246](../00246-path-coarse/README.md) found that at eight
times the original group width, 32 paths won 164 and 175 of
256 pairs with about 134 binary splits per head and query.
Four paths won 130 and 140. The wider reader paid for many
more splits. Test whether it matters **when** a reader spends
its budget. Keep 128 splits, exactly 256 child dots, per head
per query. Keep the initial cover and final vote count fixed.

## The search

Use F246's eightfold pooling for the primary decision. Repeat
at fourfold and sixteenfold widths for diagnosis. Use both
frozen F157 starts in FP32 on one RTX 3090 and all 256 F242
stories. Use Recent for layers one through three. Keep the
four previous blocks and causal current block exact in layer
four. Level zero keys are never split.

On each round rank all currently pooled entries afresh by
the query dot mean key. Keep old scores. Split the top k
entries into both children. Remove the parents. The children
and any unselected entries can win on subsequent rounds.
All remaining entries vote with log multiplicities after
the last round. No outside address hints, early exit or
additional mixing. For each scored answer query compare

* **Broad** with 32, 32, 16, 16, 8, 8, 8, 8 splits.
* **Late** with 8, 8, 8, 8, 16, 16, 32, 32 splits.
* **Even** with 16 splits in each of eight rounds.
* **Reverse** with Broad's widths, always splitting the
  lowest scoring eligible keys as a sensitivity control.

All four have eight rounds and identical live and padded key
dots. Rank only pooled entries. Use a fixed candidate array
with room to replace one parent and append its sibling for
every split, even on the first round. Reconsidering those
entries costs additional comparisons and gathers. Report
their count separately from dots, without speed claims. For
a fixed number of rounds and widths, selection can scan
O(log n) candidates per query. Eight rounds alone cannot
reach arbitrary depth in a growing tree.

## Registered decisions

Use F246's thresholds for useful recall at eightfold width.
Require Broad to get at least 163 and 165 paired wins, have
positive median spelling influence and exceed Reverse by
five percentage points with a positive lower paired 95%
bound on each start. Also require Broad to gain at least
five points and a positive lower bound over Late on both
starts to establish a benefit of concentrating work early.
Count failure of either requirement as negative. Keep
Even, the other resolutions and F246's unequal-cost Key4
and Key32 references separate from the primary decision.

Reproduce native Key4 and Base from F246 on the same inputs.
Test layout, independent FP64 interval averages, suffix
invariance, current-byte sensitivity and cost on the eight
separate pilots. Report how often any one head exposes the
complete spelling and how many initial roots get opened.
Use strict whole-spelling decisions for both variants.
Measure losses, rescues and paired gains with 5,000
whole-story bootstrap draws using NumPy seed 250. Verify
by reloading and recomputing with independent FP64 reductions
to 0.000001 bits. Recount decisions on CPU. Stop for failed
admission, failed checks, nonfinite values or any comparison
exceeding ten minutes. These are reused open tasks. No
training or closed exam.
