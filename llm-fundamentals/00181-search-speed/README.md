# F181 · A small speed crossover at 32K came with a quality cost

**Inconclusive · 29 December 2026** · Source `exp/00181` · Code `78203f64` · [Plan](../tasks/00169-search-speed.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00181/001_speed/verified.json)

**Tree32 reduced prompt time by 4.24% at 32,768 bytes, winning
12/12 rounds.** It lost 0.06704 bits/byte at the trained 8,192
length. Time32 lost 0.05036, just over the 0.05 target and ran
16.57% slower at 32K. Fixed recency met the loss budget on this
sample. No reader qualified on both costs.

## Timing the entire forward pass

Frozen F157 Dense 1461 on one RTX 4090. PyTorch 2.10.0, CUDA
12.8, BF16 autocast, CUDA graphs, batch one. [F180](../00180-search-tiled/README.md)
determines the methods. Native Full uses fused causal attention.
Tree32 and Time32 select four remote 32-byte leaves per head once
per 32 queries and summarize each rejected region with one or
eight votes respectively. TimeRecent32 uses fixed recency with eight.

| Bytes | Method | Median wall ms | GPU ms | Paired wall / Full | Faster rounds | Extra eager MiB | Private graph MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2048 | Full | 0.521 | 0.516 | 1 | — | 18 | 24 |
| | Tree32 | 2.535 | 2.529 | 5.020 | 0 | 51 | 72 |
| | Time32 | 2.649 | 2.643 | 5.249 | 0 | 61 | 80 |
| | TimeRecent32 | 2.558 | 2.552 | 4.923 | 0 | 61 | 80 |
| 8192 | Full | 2.836 | 2.829 | 1 | — | 64 | 94 |
| | Tree32 | 5.590 | 5.584 | 1.971 | 0 | 201 | 242 |
| | Time32 | 6.420 | 6.414 | 2.264 | 0 | 260 | 334 |
| | TimeRecent32 | 6.169 | 6.163 | 2.176 | 0 | 260 | 334 |
| 32768 | Full | 22.458 | 22.451 | 1 | — | 256 | 372 |
| | Tree32 | 21.502 | 21.495 | 0.958 | 12 | 819 | 1066 |
| | Time32 | 26.171 | 26.163 | 1.166 | 0 | 1141 | 1408 |
| | TimeRecent32 | 25.669 | 25.662 | 1.143 | 0 | 1141 | 1408 |

Each round averaged three different resident prompts in matched
order from F146 report row 80 onward. Each method occupied each
slot equally in 12 rounds. Paired ratios are medians within length.
All Tree32/Full ratios at 32K fell in [0.9535, 0.9678]. Each timed
call includes device input copy, projections, index building, all
four layers and final logits. Excludes graph creation, scoring and
CPU transfers. Eager peak above resident inputs and model and the
graph allocator's pool size are separate measurements. The large
gathered tables use more memory here than native fused attention.

## Quality at the training length

| Method | Bits/byte | Increase | Byte error % |
|---|---:|---:|---:|
| Full | .751626 | — | 16.62 |
| Tree32 | .818670 | .067044 | 18.03 |
| Time32 | .801989 | .050363 | 17.68 |
| TimeRecent32 | .797614 | .045988 | 17.63 |

131,072 identical targets on 16 open report rows 64–79. One start.
The 32K prompts test computation beyond training length. We have
no evidence from this timing that those predictions are useful.
This measures prompt processing only. Cached prediction, training
speed and other GPUs remain separate questions. No closed exam.

## Verification

[Code](../dev/search_speed.py) · [Tests](../dev/test_search_speed.py) · [Makefile](Makefile).
Use the F146 cache and F157 and F180 archives. Run `make test
preflight`, check admission, then `make run verify`. All 12 graph
comparisons matched eager exactly. Prefix edits confined to later
bytes left earlier logits unchanged. The largest mean validation TV
versus FP32 was 0.00726. Every quality score matched the independent
FP64 check within 0.000002. Verification repeated each third timed
prompt's last logits eagerly and reproduced all quality arrays.
A separate calculation checked times, hashes and quality. Four
fixture tests and the topic suite passed.

Next vary how much of the tree each query opens. Require exact
recovery when every leaf is visited. Separate that numerical
guarantee from better reasoning or a wall-time benefit.
