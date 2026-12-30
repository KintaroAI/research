# F236 · Can a query reopen the right part of an archived tree?

**29 December 2026** · [F230 fixed tree](../00230-forest-frontier/README.md)
· [F229 recorded branch choices](../00229-forest-replay/README.md)
· [F228 scattered prompts](../00228-fold-scatter/README.md)

Keep F230 Recent as the base in all four layers. At the last
layer each compressed entry is itself a small binary subtree.
A mean of eight consecutive keys has two children representing
four each. Open both children and descend into one. Retain all
siblings and replace each visited parent. After three such
splits a query can see two individual keys in this example.
All other addresses remain available for future reads. No node
rewrites. A full expansion can always recover all original
last-layer keys and values for this history.

Freeze both F157 Dense models. Use FP32 on one RTX 3090. Evaluate
all 128 far pairs from F228. The earlier layers still compute
every position. Only evaluate last-layer outputs at scored
positions, since this layer's output cannot feed another attention
operation. Each head decides from its own query and causal
history. It never sees the candidate byte it is about to predict.
No name cue in usable methods, training or closed exam.

* **Base** uses the Recent read directly.
* **Key** starts 4, 16 or 32 disjoint paths per head among pooled
  entries. Rank by the unweighted query dot mean key. At each
  split follow the child with the larger dot product. Break ties
  to the left. Attention always includes log counts.
* **Shift** at 32 starts moves every Key choice by half its
  128-entry node, wrapping within that node, then descends by
  the same rule. Every starting width and split count stays fixed.
* **Near** starts at the 32 newest pooled entries and follows the
  newer child. It can use a different number of dots.
* **Given** uses the known earlier address to split every pooled
  entry intersecting the first spelling down to the spelling's
  original tokens. This is a privileged diagnosis.
* **Full** reads all original keys in layer four. This is a
  quadratic fallback if used at every position. Compare also to
  the historical all-layer Dense control in F228.

## Decision and checks

Use the four separate F228 far pilots. Pin F228, stream, scores
and checkpoints. Check Dense signal by seed. Match Base against
the native F230 reader, and Full against the native Dense last
layer over Recent inputs. Recompute selected rows directly
from raw keys and values in FP64 for every policy, test edits
to future bytes, and check partitions, Shift budgets and Given
coverage. Stop on a failed [gate](00224-forest-paths.json), a
nonfinite score, a verification failure or more than ten minutes
in one command.

Primary success requires Key32 to add at least five percentage
points of paired wins over Base and Shift separately, with positive
lower 95% bounds on both starts and lower matching spelling cost
than Base. If Base has few remaining errors report that ceiling.
Also report exposure of original bytes at the scoring queries,
gains and losses versus Base, cost relative to Near, shorter
paths and the two diagnostic ceilings. Use 5,000 paired
whole-story draws with NumPy seed 236. Recompute the predictions
from a clean load, score with an alternate FP64 reduction and
audit summary metrics independently.

Count actual splits and unique key dots including routing. Track
padded work separately. The selector must not scan archived leaves.
A fixed number of starts, a linear scan of O(log n) live entries
per start and descent to individual leaves fit O(log n) work per
query at fixed block size, width and head count. Describe the
implementation overhead and archive size. These are open cases.
Do not infer wall speed from offline scoring.
