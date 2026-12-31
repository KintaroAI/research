# F456 · Extend a chronological attention tree one token at a time

**Passed for both readers** · [Plan](../tasks/00444-recsa-append.md) · [Setup](../tasks/00444-recsa-append.json)

A frozen chronological tree can append one subword at a time and
leave every completed summary in place. At 65,536 tokens, streaming
and full evaluation of the **same tree** agreed on 2,038 of 2,048
next IDs. The tree used 438.84 MiB of KV storage against 256 MiB
for dense attention. [F458](../00458-recsa-latency/README.md)
separately tests the time cost on an isolated device.

## What gets written

The cache reserves space for the chosen maximum length. Each layer
writes a leaf every step. Every eighth token closes a group and
creates a learned key and a mean value. A run of closing groups
propagates one summary at a time to the next level. The current
unfinished group must be opened when reading. Every old closed
cell is immutable. There is no rebalance. At 65,536 the last 256
steps add 256 leaves, then 32, 4, 1 and 1 summaries per head per
layer. Prefill omits incomplete summaries. The walk reuses F423's
tie order and visits at most 64 candidates per level. The live
cache takes linear space. Tree keys remain FP32, values BF16.
Both dense keys and dense values use BF16. The roughly 1.71-fold
storage ratio includes both the wider key and the extra cells.

## Results

Eight disjoint report windows, last 256 positions at every length,
same actual input IDs in both modes, batch one, F420 step 800.
KL is from full to streaming. Δ is streaming minus full true target
loss. All losses and divergences in bits. Tail and maximum are
absolute changes of target loss. Memory counts allocated KV only.

| Reader | Length | Mean KL | Top ID agreement | Δ | p99 | Max | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1,024 | .000246 | 99.71% | −.001238 | .089 | .175 | 4 |
| Dense | 4,096 | .000279 | 99.02% | −.000645 | .089 | .171 | 16 |
| Dense | 16,384 | .000211 | 98.68% | +.000126 | .089 | .269 | 64 |
| Dense | 65,536 | .000201 | 99.37% | +.001199 | .090 | .267 | 256 |
| Tree | 1,024 | .000705 | 99.12% | +.000138 | .154 | 1.035 | 6.84 |
| Tree | 4,096 | .000683 | 99.27% | +.000655 | .154 | 3.058 | 27.38 |
| Tree | 16,384 | .000975 | 99.51% | −.001880 | .110 | 1.993 | 109.69 |
| Tree | 65,536 | .000601 | 99.51% | +.000234 | .105 | .931 | 438.84 |

The means hide occasional large changes. For example, the largest
4K divergence occurs at zero-based window 5, target 3,861.
After Molly speaks, both modes prefer an opening quote. Probability
of the correct next ID `Molly` rises from 1.14% to 9.47%. At 65K,
window 4, target 65,336, both prefer ` mark` but its probability
falls from 78.85% to 41.37%. At 1K, window 6, target 975, the
favorite changes from ` motorcycle` to ` boy`. The latter is
correct. The tree's larger tail is consistent with a discrete
route changing after a small numerical perturbation. These
examples do not isolate which operation caused the change.

## Checks and limits

Synthetic input maximum absolute attention discrepancy .0001221.
Tie parents, carry counts, prior closed cells and invariance to
changes in unused cells passed. Both 1K F431 anchors reproduced.
The four real lengths all clear KL .01, top ID 97%, absolute
mean loss shift .01 and p99 .5. Fresh process replay compares
arrays exactly. The CPU audit checks alignment and recomputes
storage, statistics and verdicts. This is a frozen-model check.
Free-running outputs can diverge after a single changed choice.
The test cannot establish comprehension or update compatibility.

## Reproduce

Use source `7c03ca9b` or tag `exp/00456` and the RTX 3090 setup
in [development](../CLAUDE.md). Restore F257, F258, F415, F420,
F423, F431 and their inputs. Set CACHE to the prepared TinyStories
directory. Run `make test preflight run verify OUT=/fresh/path`.
Archives live under `~/data/research/llm-fundamentals/exp_00456/`.
`001_append/outputs.npz` includes each target, both top IDs,
losses and the full distributions at worst KL per window.
