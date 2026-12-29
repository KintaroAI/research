# F196 · Can a Tree afford an exceptional key?

**Stopped before timing** · [Plan](../tasks/00184-branch-cost.md)
· Code `34c9380d` · `exp/00196`
· [Setup and measured discrepancies](/home/user/data/research/llm-fundamentals/exp_00196/001_cost/setup.json)

## Method

Compare Dense, one mean per older range (Tree), two chronological
means (Tree2), a random entry and the remaining mean (TreeRandom)
and a key selected by distance plus the remaining mean (Key).
Keep the current causal block and preceding block exact. For Key,
each head chooses the farthest item from a 128-token mean. At
successively doubled ranges the two child winners compete against
the new mean. This keeps the work per competing pair bounded.
The selection is discrete. The gathered key and value and the
mean of all remaining entries receive gradients. Each gets one
attention vote regardless of the number of bytes it represents.
See the [operator](../dev/branch_tree.py) and
[tests](../dev/test_branch_tree.py).

## Results and decision

On the 4090 all 15 model and shape combinations passed the input,
causality, nonzero update and zero-rate checks. First-step loss
differences were zero. Compare the relative norm of the difference
in eager and captured weight changes at 2 × 8,192 on synthetic bytes.

| Reader | After one step | After eight |
|---|---:|---:|
| Dense | 2.381% | 0.254% |
| Tree | 0.103% | 0.206% |
| Tree2 | 0.677% | 0.352% |
| TreeRandom | 1.835% | 0.365% |
| Key | 3.553% | 1.018% |

The largest one-step difference was 3.813% for Key at 1 × 32,768.
The 2% prerequisite failed even for Dense at 8K. No timed advantage
can be claimed. [F199](../00199-branch-replay/README.md) separates
variation across eager runs from variation due to graph capture.

A separate exhaustive diagnostic used F157 Dense projections on
two validation rows. Across 10,080 head, range and layer choices
the competition selected the exact farthest key 6,968 times.
Mean selected squared distance divided by the maximum was 97.30%.
This includes leaf ranges with exact selection by construction.
The statistic does not measure retrieval or prediction quality.

## Reproduction

With the F157 cache and archive available, run in this directory.

```sh
make OUT="$(mktemp -d)" CACHE=/tmp/tinystories-f146 test operator preflight
```

The relative difference is stochastic. The archived measurements
specify which gate stopped the study. The CPU and CUDA fixtures,
including ties, and the shared tests passed before close. No model
fit or closed evaluation was run.
