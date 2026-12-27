# F00022 · From Shakespeare to TinyStories with small groups of experts

**Complete · 2026-12-27** · Source `exp/00022` · [Plan](../tasks/00009-tiny-experts.md) · [Model](../dev/tiny_experts.py) · [Makefile](Makefile)

**Choosing individual units learned Shakespeare best initially and lost the most after the switch.**
Two groups of 100 finished 0.0995 bits per byte better on Shakespeare than 200 individuals, at a cost
of 0.0098 on TinyStories. This meets the planned comparison between those endpoints. Groups of ten
learned stories best. Every routed model lost over 1.6 bits per byte on Shakespeare.

[Explore the paired curves](/home/user/data/research/llm-fundamentals/exp_00022/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00022/summary.json)

## A fair change in grouping

One three-block, width-128 causal Transformer receives UTF-8 bytes. The middle feedforward
layer contains 2,000 candidate units. For each byte, compute the mean squared GELU response
within each group, keep groups with the largest response, zero all other responses and normalize
the winners to unit RMS across 200 active units. Both projections are computed densely. AdamW
momentum can continue to move inactive parameters. The score is a hidden response, with no
access to the correct next byte. There is no separate domain label, replay, teacher or balancing loss.

All routed arms start with identical 1,022,976 weights. Dense has 562,176 parameters and uses
all 200 units in the middle layer. Shared parameters start identically across all five models.
For Dense and the routed arms, train for 1,536 steps on Shakespeare, then 2,048 on stories.
Each step contains 16 blocks of 128 targets. These are 3,145,728 and 4,194,304 byte predictions.
Shuffle blocks without replacement until the stream runs out. The optimizer keeps its moments
through the switch. Fresh starts directly on the same stories and has its own 64-step warmup.
It is a descriptive reference since the others have both extra practice and different optimizer state.

## Results

All losses are held-out bits per byte, lower is better. The increase measures the old skill lost.
Every applicable acquisition gate passed. Each column uses the same 65,536 target bytes per corpus.

| Model | Shakespeare before | Shakespeare after | Increase | Stories after | Train and checks, seconds |
|---|---:|---:|---:|---:|---:|
| Dense | 2.6329 | 4.3309 | 1.6980 | 1.5581 | 43.3 |
| 20 groups of 100 | 2.5582 | 4.1837 | 1.6256 | 1.5334 | 44.0 |
| 200 groups of 10 | 2.4834 | 4.2760 | 1.7926 | 1.5099 | 43.1 |
| 2,000 individual units | 2.4344 | 4.2832 | 1.8488 | 1.5236 | 42.2 |
| Fresh on stories | — | 4.4281 | — | 1.7068 | 23.5 |

All continuing models ended with better story scores than Fresh. No arm protected the original skill.
The 0.0234 story gap between the coarsest grouping and groups of ten exceeds the planned 0.02
allowance. There is no single winner across all three groupings.

## Is the route responsible?

For each of the first 8,192 Shakespeare targets, save the selections made just before the switch.
At the end force exactly those indices for each context. Everything else, including the values
read at those indices, uses the final weights. These choices were never used in training.

| Group width | Winners still in use | Normal BPB on subset | Forced BPB on subset | Final traffic overlap across domains |
|---:|---:|---:|---:|---:|
| 100 | 65.08% | 4.0701 | 4.0797 | 94.07% |
| 10 | 47.01% | 4.1825 | 4.0791 | 92.26% |
| 1 | 30.99% | 4.1972 | 3.9719 | 91.83% |

The forced route helps most in the finest model. It still leaves a large deficit. Traffic overlap
sums the smaller frequencies per group across the two corpora. High overlap can coexist with
different choices for individual contexts and does not tell us what a unit represents.
The busiest one-percent measure in the viewer rounds up to a whole group.

## Checks and limitations

One exploratory seed (2701), a single RTX 3090, PyTorch 2.10.0+cu128 in FP32. No coherence
judgment or sparse speed claim. The two corpora differ in size and style. We measured the
first validation blocks, with fixed boundaries. No aligned 128-byte evaluation target block
occurred in sampled training windows. One such block recurs unaligned in the unused story pool.
A separate CPU reference checked the selected rows and loss calculation.

Use the tracked Shakespeare [text](../00001-karpathy-gpt-local/input.txt) and raw TinyStories
shards 00 for validation and 02 for training, available with
`cd ../dev && venv/bin/python prepare_data.py --download-only`. From this experiment directory
run `make test run verify page OUT=/tmp/experts22` with Python 3.12, NumPy and the indicated
CUDA build of PyTorch in the development venv. Use a new folder. The archive contains checksums,
per-block losses, expert counts, selected routes, weights and optimizer state.
The training script at commit `4cdf358e` matches the recorded source digest. The tag includes
one verification change to recompute traffic on the original device. All endpoint losses,
accuracies, choices and route interventions were reproduced from checkpoints.
The [tests](../dev/test_tiny_experts.py) cover future masking, selection, gradients and sampling.

Next, grow the candidate bank tenfold while keeping 200 active units and identical inputs.

When rebuilding the source archive for later experiments, run
`make manifest OUT=/path/to/your/rebuilt/folder` after generating the page. The later
readers check SHA256SUMS before loading weights or prediction scores. The published
archive already contains this file.
