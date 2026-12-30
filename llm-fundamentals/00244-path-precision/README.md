# F244 · Key4 against BF16 FlashAttention

**Passed at 8K, narrowly on speed**
· [Plan](../tasks/00232-path-precision.md)
· [Kernels](../dev/precision_kernel.py) · [Driver](../dev/path_precision.py)
· [Tests](../dev/test_path_precision.py) · [Audit](../dev/audit244.py)
· Source `ce963088` · `exp/00244`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00244/001_precision/verified.json)

**Key4 reached 1.26× the throughput of BF16 Dense with fused
FlashAttention at 8,192 bytes.** It kept every spelling preference
of the FP32 implementation on both starts. At 2K it was slightly
slower than Dense. At 32K it reached 2.64–2.65× Dense. The longer
lengths test runtime only.

Key4 still cost 0.0215 and 0.0280 extra bits per byte on ordinary
8K text compared with Dense. Most of that gap was already present
in the fixed Recent tree. Key4 also needed a larger graph memory
pool than Dense or Recent.

## What changed

Use the two frozen [F157](../00157-story-normalized-long/README.md)
TinyStories models on an RTX 3090. All three readers run on the
same prompts in BF16 autocast with FP32 residuals. PyTorch uses
BF16 projections and FP32 query and key normalization before
casting back. Dense explicitly enables only causal FlashAttention.

* **Recent** uses the exact window and recent-first partition
  from [F230](../00230-forest-frontier/README.md). It keeps the
  current causal 128-byte block, one previous block in layers 1–3
  and four in layer 4. Older blocks contribute ordered means.
* **Key4** uses the same kernel but saves the last layer's scores
  for pooled entries. In every eligible query and head it opens
  four paths toward high-scoring leaves, retaining the siblings.
  There is no answer cue. The largest four scores are chosen
  before adding the count bias.

The tree kernel indexes 128-row pages directly. It processes the
current causal page first and then the older pages with an online
softmax. Keys, values and each level of means are BF16. Attention
accumulators and the softmax denominator are FP32. Probabilities
are cast to BF16 for the product with values. The path kernel
uses FP32 ranking scores, child comparisons and corrections,
then casts its output to BF16.

Compared with [F240](../00240-path-prefill/README.md) this removes
the large gathered K/V tables and the repeated ranking matrix
multiplication. The implementation retains exactly the eligible
ranking scores. It still uses O(T log T) attention work and
temporary scores at fixed width and path count. The comparison
changes kernels, graph capture and precision together.

## Throughput by length

Starts 1461 / 1462. Each time is the median milliseconds to process
the same **262,144 bytes** in batches of two. At each length we
reshape the stream into complete prompts. Speed is the median
within-order throughput ratio to Dense across all six arm orders.
Each CUDA graph includes the full forward pass and all logits.
Time includes a device input copy, dynamic archive construction
and path search. Exclude host transfer, static layout setup, graph
capture, compilation and scoring.

| Bytes per prompt | Dense ms | Recent ms | Key4 ms | Recent speed | Key4 speed |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 126.31 / 127.62 | 121.87 / 122.60 | 129.21 / 130.01 | 1.035 / 1.041 | 0.977 / 0.982 |
| 4,096 | 133.99 / 135.01 | 116.64 / 117.32 | 127.50 / 128.31 | 1.147 / 1.149 | 1.050 / 1.051 |
| 8,192 | 161.83 / 162.81 | 114.46 / 115.04 | 128.51 / 129.29 | 1.413 / 1.418 | 1.259 / 1.258 |
| 16,384 | 223.57 / 225.45 | 115.48 / 116.31 | 132.16 / 133.30 | 1.931 / 1.937 | 1.688 / 1.692 |
| 32,768 | 346.78 / 350.01 | 112.33 / 113.07 | 131.38 / 131.82 | 3.080 / 3.094 | 2.642 / 2.653 |

The 8K speed ratios ranged from 1.247 to 1.260 on start 1461
and 1.258 to 1.265 on 1462. The planned 1.25× threshold applied
to the medians. One measurement fell below it. This margin needs
replication on other devices. Recent was faster than Key4 at all
five lengths.

| Bytes | Dense and Recent eager / pool MiB | Key4 eager / pool MiB |
|---:|---:|---:|
| 2,048 | 32 / 42 | 41 / 62 |
| 4,096 | 64 / 94 | 96 / 124 |
| 8,192 | 128 / 174 | 218 / 256 |
| 16,384 | 256 / 370 | 479 / 580 |
| 32,768 | 512 / 738 | 1,037 / 1,232 |

Eager is peak PyTorch allocation above the resident baseline
during a separate forward. Pool is the graph's private allocator
reservation. They are separate measures and match across starts
to the nearest MiB. These are prompt processing costs. For
incremental K/V storage see [F232](../00232-forest-stream/README.md).

## Quality at the trained length

Use F240's 128 far pairs from [F228](../00228-fold-scatter/README.md)
and 32 ordinary report windows 256–287. A paired win requires
both correct preferences when the first spelling changes. Bits
per spelling include all bytes of the matching completion.
Delta BPB is each reader's change from its own FP32 result.

| Start | Reader | Wins /128 | Bits per spelling | Bits/byte | Delta BPB |
|---|---|---:|---:|---:|---:|
| 1461 | Dense | 108 | 4.676 | 0.759829 | +0.000347 |
| 1461 | Recent | 85 | 5.887 | 0.781472 | +0.000539 |
| 1461 | Key4 | 108 | 4.651 | 0.781354 | +0.000501 |
| 1462 | Dense | 114 | 4.115 | 0.750053 | +0.000218 |
| 1462 | Recent | 87 | 5.694 | 0.778042 | +0.000315 |
| 1462 | Key4 | 108 | 4.444 | 0.778089 | +0.000378 |

Key4 gained 23 pairs and lost none on start 1461 compared with
Recent. It gained 23 and lost two on 1462. Gains in percentage
points were 17.97 [10.94, 25.00] and 16.41 [9.38, 23.44].
Both cleared five points and had positive lower bounds. Key4
remained within the planned 0.005 BPB of both BF16 Recent
and FP32 Key4.

The BPB advantage over Recent was +0.000118 [−0.000105,
+0.000354] and −0.000048 [−0.000281, +0.000198].
The intervals include zero. Brackets are 95% intervals from
5,000 paired whole-story or whole-passage resamples with NumPy
seed 244.

## Two different precision checks

**Same BF16 inputs.** For each scored query and head, repeat
[F236](../00236-forest-paths/README.md)'s selection with FP32 dot
products over the same rounded keys and queries. Match each
selected parent and terminal leaf, ignoring ordering among the
four paths. These two addresses identify every intervening split.
All **27,136 of 27,136 paths** agreed on each start, above the
99.9% target. This checks implementation fidelity.

**BF16 versus FP32.** The two Key4 readers agreed on every
individual preference and paired decision. Their numerical
scores did change. Across 512 spelling scores per start the
mean absolute differences were 0.073 and 0.073 bits and maxima
were 1.227 and 1.335 bits. BF16 Recent also kept all choices.
Dense changed one and two individual preferences respectively.
Matching the path reference on BF16 inputs does not establish
that the paths themselves are identical across precisions.

## Checks and scope

All 992 layouts passed. Each of the 30 captured graphs exactly
reproduced the corresponding eager logits. Editing the suffix
left all earlier predictions unchanged. The smallest maximum
suffix change was 15.656. Omitting the path correction changed
pilot attention outputs by at least 0.195 at their maxima.
Relative RMS error against direct FP64 attention over the
same rounded entries was at most 0.180% in any of 24 sampled
arm, layer and start checks. The limit was 1%.

Six CPU and synthetic GPU tests and the shared suite passed.
A fresh process reloaded both readers, rescored the names and
text with alternate FP64 reductions, checked all path counts
again and independently recounted timing and quality decisions.
The closed exam stayed sealed. No learning took place.
These repeated open cases do not test generalization to new
stories, longer-context quality or autoregressive throughput.

## Reproduction

Use the RTX 3090, PyTorch 2.10, Triton 3.6 and the archives
in the [Makefile](Makefile). From here set CACHE to the F146
cache. Verify admission after preflight.

```sh
export OUT=$(mktemp -d)
make test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ../dev/venv/bin/python -B ../dev/test_path_precision.py
make preflight
```

```sh
make run verify
```
