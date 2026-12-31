# F458 · Cached tree reads were 4.9 times faster at 262,144 positions with CUDA graphs

**Passed in both modes.** [Plan](../tasks/00446-recsa-latency.md)
· [Checks](../tasks/00446-recsa-latency.json)
· [Steps](../dev/recsa_step.py) · [Benchmark](../dev/recsa_latency.py)
· [Tests](../dev/test_recsa_latency.py) · [CPU audit](../dev/audit458.py)
· Source `33a96abe` · `exp/00458`

**In a replay of 64 known subwords ending at 262,144, the tree
took 0.349 ms per subword. Dense attention took 1.719 ms.** With
ordinary Python dispatch the difference was much smaller, 2.83
versus 3.38 ms. Both readers already had the earlier words in
a live cache. [F429](../00429-recsa-scale/README.md) measures
the separate cost of processing that initial prompt.

## Main comparison

One stream, same RTX 3090, F420 readers, frozen weights. Use
[F456](../00456-recsa-append/README.md)'s incremental cache, causal
prefix and precision. Each step updates four layers, completes any
pending summaries and computes logits over all 10,000 subwords.
Dense attention uses PyTorch's FlashAttention backend. The tree
uses its single-query Triton walk. Eager dispatches from Python.
Graph records 64 successive operations once and replays on-device.
The graph knows the exact positions, lengths and update schedule.
It does not know the contents by construction. We supply the next
ID from the real stream. There is no sampling.

Wall microseconds per subword. Entries average the two sweep medians.
The last two columns are per-sweep dense time divided by tree time.

| Length | Dense graph | Tree graph | Dense eager | Tree eager | Graph ratios | Eager ratios |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 317.24 | 288.39 | 3,344 | 2,738 | 1.0995 / 1.1005 | 1.224 / 1.218 |
| 8,192 | 374.44 | 310.70 | 3,388 | 2,827 | 1.205 / 1.205 | 1.206 / 1.191 |
| 32,768 | 539.39 | 312.07 | 3,410 | 2,804 | 1.728 / 1.729 | 1.232 / 1.200 |
| 65,536 | 712.24 | 335.79 | 3,360 | 2,828 | 2.119 / 2.123 | 1.190 / 1.186 |
| 131,072 | 1,034.08 | 342.17 | 3,367 | 2,834 | 3.023 / 3.022 | 1.188 / 1.188 |
| 262,144 | 1,718.52 | 348.95 | 3,383 | 2,834 | 4.923 / 4.927 | 1.196 / 1.191 |

Two sweeps in opposite length order, eight paired timing blocks
of each kind per length in each sweep. All series alternate arm
order. Device-event and wall averages differed by under .3
microseconds per token in every row. At the 1.10 threshold the
first sustained graph advantage was at 8,192. At 1K a single
sweep missed by .00046. The eager comparison passed from 1K,
but both curves were nearly flat. Python overhead and the
different dense rotary and tree paths matter at small sizes.

## What the speedup costs

Dense KV storage was 1,024 MiB at the longest length. The tree
needed 1,755.375 MiB due to FP32 keys plus extra summaries.
Dense uses BF16 keys. Both store BF16 values. Graph capture itself
took a median 258 ms for dense and 214 ms for tree, outside the
timed replay. The benchmark excludes prefill, sampling, transport,
capture and unrelated retrieval. The last step closes all eligible
levels at these lengths. One graph applies to this set of positions.
A deployment would have to handle advancing positions, capture
costs, sampling and diverse batch sizes.

Repeated prefill and append are only approximately equivalent
in this precision. F456 checked both through 65,536. Here we check
incremental eager versus graph at all lengths up through 262,144,
including a poisoned tail, input mutation, old cell invariance
and exact logits and cache fingerprints. The longer two lengths
have no quality validation against a full recomputation here.
Fast retrieval of the wrong branch remains possible.

## Verification

Use [Makefile](Makefile), GPU 0, the F146 cache and F456 inputs.
Run `make test preflight`, then `make run verify` in a fresh OUT
on an otherwise free device. Snapshots before and after every
timing series found only this compute process. A fresh process
reconstructed all logits and cache fingerprints. An independent
CPU audit verified 384 blocks, memory, medians and both decisions.
The verifier recomputes decisions from the actual observations.
Timings vary across runs. Both development suites passed.
All measurements are under
`~/data/research/llm-fundamentals/exp_00458/001_latency/`.
