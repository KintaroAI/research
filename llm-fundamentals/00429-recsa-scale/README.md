# F429 · Fused prefill beat FlashAttention from 65,536 subwords

**Speed criterion passed in two processes on the 3090.**
[Design](../tasks/00417-recsa-scale.md) · [Gates](../tasks/00417-recsa-scale.json)
· [Runner](../dev/recsa_scale.py) · [Walk](../dev/recsa_walk.py)
· [Tests](../dev/test_recsa_scale.py) · [CPU recount](../dev/audit429.py)
· Source `87807026` · `exp/00429`
· [Results](/home/user/data/research/llm-fundamentals/exp_00429/001_scale/verified.json)

**The tree processed all 262,144 positions in about half a second.
Dense took 2.27 to 2.29 seconds.** At 32,768 Dense remained faster.
This measures prompt processing only. [F431](../00431-recsa-distance/README.md)
tests whether an answer depends on a distant part of the input.

## Where the work crosses over

Use the original [F423](../00423-recsa-kernel/README.md) implementation,
F258 weights, F415 key pools and F257 open text. Keep the four-layer
width-256 reader, causal FlashAttention, batch one, BF16 projections
and FP32 residuals. Run through every final hidden state. Time
embedding lookup, tree construction, rotary application, attention
and all other layers with CUDA events. Exclude building the fixed
rotary table, compilation, input transfers and the vocabulary head.
F423 measured that head separately on 1,024 positions at .13 ms.

| Subwords | Dense ms, two passes | Fused ms, two passes | Dense / Fused | Dense MiB | Fused MiB |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 49.09 / 49.34 | 52.89 / 53.12 | .93 / .93 | 288 | 352 |
| 65,536 | 162.01 / 163.04 | 123.37 / 124.37 | 1.31 / 1.31 | 576 | 704 |
| 131,072 | 589.12 / 595.29 | 247.11 / 249.46 | 2.38 / 2.39 | 1,152 | 1,408 |
| 262,144 | 2,268.85 / 2,291.46 | 507.05 / 510.49 | 4.47 / 4.49 | 2,304 | 2,816 |

Both 32K anchors matched F423 well inside the 25% tolerance.
The first tested length at which the tree beat Dense by at least
10% and kept the lead was 65,536. The precise crossing is unknown.
Peak temporary allocated memory above baseline was **22% higher**
with the tree. Both grew linearly. FlashAttention already avoids
storing the quadratic score array.

| Subwords | Tree levels | Mean scores per head and query | Scores at last query | Of those, in final mixture | Padded lanes |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 4 | 210.01 | 256 | 232 | 256 |
| 65,536 | 5 | 234.50 | 272 | 240 | 320 |
| 131,072 | 5 | 250.50 | 288 | 256 | 320 |
| 262,144 | 5 | 270.50 | 320 | 288 | 320 |

Each level has up to 64 scores. Eight selected parents give way
to their children. The number of levels grows logarithmically at
fixed width and fanout. Dense has 131,072.5 valid scores per query
on average at the largest length. The much smaller tree score count
does not translate directly into the same hardware speedup.

## Verify

Use the [Makefile](Makefile) with the F146 CACHE and a fresh OUT.
Run `make test preflight`, check the setup, admit, then run
`make run verify` on a free RTX 3090. Each process checks finite
outputs, warms three times and alternates eight single-call blocks
per method. Report medians and peak memory. Reverse the starting
order on replay.

Six setup groups passed. The runner reproduced F423 predictions
and costs exactly and checked full expansion at length 64.
Across four lengths, 32 sampled first-layer positions including
the final one and four heads each, no omitted score beat the
selection threshold. Every prefix was covered once. The largest
FP32 difference against separate gathered evaluation of those
paths was 1.50 × 10⁻⁷ or less. The CPU recount checked both
event logs and counts. Both development suites passed.

The tested reader trained at 1,024 positions. These prefill times
cannot establish quality, incremental decoding performance,
training cost or an advantage on a different GPU or model.
