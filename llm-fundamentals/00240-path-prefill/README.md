# F240 · Four paths per head on every prompt position

**Passed fidelity, paired retrieval and FP32 speed**
· [Plan](../tasks/00228-path-prefill.md) · [Kernel](../dev/key4_kernel.py)
· [Driver](../dev/path_prefill.py) · [Tests](../dev/test_path_prefill.py)
· [Audit](../dev/audit240.py) · Source `e96c78c6` · `exp/00240`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00240/001_prefill/verified.json)

**The full-prompt Key4 reader matched all 108 of 128 paired
wins on each start from [F236](../00236-forest-paths/README.md).
Throughput was 1.75× Dense in FP32.** Against the fixed Recent
tree, opening paths gave 23 and 21 extra paired wins and cost
about 6% extra prompt time. Ordinary text loss was essentially
unchanged from Recent. Dense still had lower loss and used much
less peak GPU memory.

## Replace four votes per head

Use both frozen [F157](../00157-story-normalized-long/README.md)
TinyStories readers on an RTX 3090 in FP32. Recent keeps the
current causal 128-byte block and one prior block in layers 1–3,
four in layer 4. It fills a logarithmic number of older blocks
with ordered means, protecting recent detail as in
[F230](../00230-forest-frontier/README.md).

Key4 keeps layers 1–3 unchanged. The last layer stores the original
keys and values and all binary levels on the GPU. A node covering
a group of width w starting at position a has heap address
`(T + a) / w` for T = 8,192. Its two children have addresses
`2i` and `2i+1`. This permits direct reads at every depth.

For every query and head with pooled history, rank all eligible
means by dot product before adding the count bias. The first
896 positions have no pooled entries. At all later positions
select four disjoint starts, descend toward the higher scoring
child, keep the sibling and repeat to individual bytes. A tied
child score chooses the left. The model has no knowledge of
name locations or scored positions. Every prompt position
receives a prediction.

The implementation first computes ordinary weighted Recent attention
and its log normalizer L. Each entry contributes weight
`w × exp(dot(q,k)/8 − L)`. A Triton kernel subtracts the four
selected weights and weighted values from the original denominator
of one and the original output. It then adds the weights and
weighted values of the new disjoint entries and divides the
updated numerator by the updated denominator. This avoids a
second large attention read. A separate matrix multiplication
does repeat the pooled key scores for ranking.

## All-position fidelity and retrieval

As in F236, use all 128 far cases from
[F228](../00228-fold-scatter/README.md). Each story has two
versions of the first spelling and two candidate completions.
A paired win requires the two correct preferences. Bits measure
cost per correct spelling, summed over the bytes of that spelling.
Pooled counts the 46 stories where at least one scored position
needed pooled entries to cover the entire earlier spelling in
Recent. These are the same open stories as before.

| Start | Reader | Wins /128 | Pooled /46 | Matching bits |
|---|---|---:|---:|---:|
| 1461 | Dense | 109 | 36 | 4.670 |
| 1461 | Recent | 85 | 12 | 5.882 |
| 1461 | Key4 | 108 | 35 | 4.650 |
| 1462 | Dense | 114 | 38 | 4.114 |
| 1462 | Recent | 87 | 14 | 5.683 |
| 1462 | Key4 | 108 | 36 | 4.435 |

The Key4 scores matched the earlier selective calculation within
0.000040 and 0.000052 bits across 512 complete spelling scores
per start. This cleared the 0.001-bit limit. All 256 individual
preferences and all 128 paired decisions agreed per start.

Key4 gained 23 pairs and lost zero against Recent on start 1461,
and gained 23 while losing two on 1462. Net gains were 17.97
[11.72, 25.00] and 16.41 [9.38, 23.44] percentage points.
Both cleared five points with positive lower bounds.

## Ordinary text and wall time

Report windows 256–287. Time covers 32 resident prompts of
8,192 bytes in pairs. Each of the six arm orders includes warmup
and synchronized full-model measurement. Include packing,
search, archive construction and all logits. Exclude compilation,
input transfer, static layout setup and scoring. Times are
medians. Throughput ratios use within-order times. Peak is
maximum PyTorch allocation including resident tensors.

| Start | Reader | Bits/byte | ms | Relative throughput | Peak MiB |
|---|---|---:|---:|---:|---:|
| 1461 | Dense | 0.759483 | 710.3 | 1.000× | 262 |
| 1461 | Recent | 0.780932 | 383.6 | 1.852× | 829 |
| 1461 | Key4 | 0.780853 | 406.9 | 1.746× | 1,210 |
| 1462 | Dense | 0.749834 | 716.2 | 1.000× | 274 |
| 1462 | Recent | 0.777727 | 386.2 | 1.854× | 841 |
| 1462 | Key4 | 0.777711 | 410.2 | 1.747× | 1,222 |

Key4 stayed within 0.005 bits/byte of Recent. Its nominal gains
of 0.000079 [−0.000131, 0.000305] and 0.000015 [−0.000213,
0.000259] are too small to distinguish from zero. Key4 cost
0.02137 and 0.02788 bits/byte more than Dense. Brackets give
95% intervals over 5,000 paired whole-passage or whole-story
resamples with NumPy seed 240.

The 1.25× Dense speed requirement passed on both starts. Key4
reached 94.3% and 94.2% of Recent throughput. The comparison
uses PyTorch 2.10 and Triton 3.6 on the same GPU. It does not
establish any speed advantage over optimized BF16 attention.

## Attention work

Average millions of key dots per 8K prompt, one head per layer
summed over four layers. Multiply by four for all heads. Active
entries count only final votes. Dots include repeated ranking
and both children at each split. Padded counts rectangular
scores and both children at every potential step, even when a
branch finished early. They describe the shape of the work.
A fused backend may skip masked entries.

| Reader | Active entries | Dots | Padded |
|---|---:|---:|---:|
| Dense | 134.234 | 134.234 | 268.435 |
| Recent | 29.590 | 29.590 | 35.619 |
| Key4 1461 | 29.650 | 32.380 | 43.382 |
| Key4 1462 | 29.651 | 32.383 | 43.382 |

Key4 made 8.24 and 8.44 actual splits per eligible query and
head. The four paths start at widths 2–32, with up to five
steps each. Repeating the rank scores adds 2.671 million
eligible dots or 7.471 million padded. At batch two this
temporary tensor occupies 228 MiB. The last-layer heap uses
32 MiB per prompt including its alignment page. Reusing ranks
or avoiding padding could reduce the memory cost.

The main read and four ranking reductions scan a logarithmic
number of fixed-size blocks. Each of four paths walks a
logarithmic depth. The complete heap has linear size. Thus this
policy uses O(T log T) attention work over a prompt at fixed
width, block size and number of paths. We measured only 8K.

## Checks and scope

The open pilot selected one warp per program on warmed timings.
The original Dense controls retained 109 and 114 paired wins.
Ordinary control costs matched F230 within 1.89e−7 bits/byte.
All 64 layouts passed. Suffix edits had zero effect on earlier
predictions and changed later logits by at least 14.31 at their
maximum. Over 192 sampled head outputs the largest discrepancy
from an independent FP64 read on F236 partitions was 1.65e−6
or less. Omitting path refinement produced a discrepancy above
0.012 on each start. The largest discrepancy on all four pilot
stories was under 0.000037 bits.

The initial preflight stopped on a missing import in the audit
helper. After fixing it and adding an audit test, all five CPU
and synthetic GPU tests passed and preflight was repeated.
A separate process reloaded both models, recomputed scores
with alternate FP64 reductions and verified the decisions,
work counts and timing summaries. The shared suite passed.
The closed exam stayed sealed. There was no training, held-out
transfer test or incremental generation measurement.

## Reproduction

Use the archives in the [Makefile](Makefile), the topic Python
environment and an RTX 3090. Set CACHE to the verified F146
cache. From this directory run the tests and preflight, then
check admission before comparison.

```sh
export OUT=$(mktemp -d)
make test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ../dev/venv/bin/python -B ../dev/test_path_prefill.py
make preflight
```

```sh
make run verify
```
