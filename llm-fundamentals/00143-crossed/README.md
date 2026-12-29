# F00143 · Can crossed blocks replace two quadratic operations?

**Complete · 28 December 2026** · Source `exp/00143` (`1d0b7ab8`) · [Plan](../tasks/00131-crossed.md) · [Implementation](../dev/crossed.py) · [Research notes and papers](research.md) · [Makefile](Makefile)

**Yes for this pilot.** Cross has 1.64M parameters, reads older
blocks in logarithmically many summaries and learns next-byte
prediction. On an RTX 4090 a full update was **1.31× faster at
16,384 bytes** and **2.90× faster at 32,768** than a fused dense
Transformer of the same width. At our training shape of 8 × 2,048
it took **44% longer**. The faster long-context runs measured cost
only. All learning tests used 2,048 bytes.

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00143/001_crossed/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00143/001_crossed/summary.json) · [Timing samples](/home/user/data/research/llm-fundamentals/exp_00143/001_crossed/timing.json) · [Checkpoint audit](/home/user/data/research/llm-fundamentals/exp_00143/verify.log)

## What the model reads

1. **Channels.** Divide 256 features into four bundles A, B, C, D
   of 64 each. Pack two 128-wide maps for each of QKV, output,
   feedforward expansion and contraction. Layers 1 and 3 use AB/CD.
   Layers 2 and 4 use AC/BD. Permute the residual stream with the
   features and undo the final permutation before readout. This
   provides paths between all four bundles in two layers.
2. **Nearby bytes.** Each query sees the preceding 128-byte
   block and the visible part of its own block. Right-aligned
   causal attention processes all blocks as a batch.
3. **Earlier bytes.** Average projected keys and values over
   disjoint ranges of 1, 2, 4, 8, … older blocks going back from
   there. A query in block 16 gets summaries of blocks 14, 12–13,
   8–11 and 1–7, full block 15 and the visible part of 16.
   FP32 cumulative sums over block means allow two reads per range.
   No sorting or all-pairs relevance test is required.

Use one empty previous block at the beginning and zero K/V pairs
for unused summary slots. These participate in the softmax and
can dilute attention. The number of slots is fixed by the declared
context length. Use the same capacity for training, prefix checks
and streaming. A different capacity can change earlier scores.
LayerNorm still shares mean and variance across all channels.
The table of 256 byte embeddings and the final readout share weights.

## Cost of one layer

Let T be bytes, D width, P group width, B block size and
R = ceil(log₂(T/B)) for a whole number of blocks.

| Operation | Dense | Cross |
|---|---:|---:|
| QKV, output, two feedforward products in MACs | 12TD² | 12TDP |
| Causal attention slots per head | T(T+1)/2 | T(B + (B+1)/2 + R) |
| Rectangular slots per head before triangular masking | T² | T(2B + R) |
| Older pairs built by prefix sums | 0 | O(TD + (T/B)DR) |

For fixed B, P, D, vocabulary and depth this gives **O(T log T)**
work. All four projection matrices store and multiply only their
active blocks. At fixed group size, projection work is linear in
D per layer. For wider networks a new pairing stage for each
doubling would require O(log D) stages for all-to-all reach. That
extension is a proposal. Only D=256 was trained with crossed groups.
If both dimensions grow the costs multiply. The common output layer
adds T × D × vocabulary size MACs. A much larger vocabulary could
dominate. These counts are independent of implementation overhead.

At 32,768 the number of causal slots per head fell from
536,887,296 to 6,569,984. Dense fused attention already avoids
storing the full score matrix. Cross uses extra packed buffers.
It peaked at **1,707 MiB** versus **1,463 MiB** for Dense during
those updates. Neither the theoretical slot ratio nor parameter
count predicts the measured speed or memory.

## Same training bytes

Use four pre-norm layers, head size 64, fixed sinusoidal positions,
4× GeLU feedforward expansion, BF16 autocast with FP32 parameters
and fused PyTorch Flash SDPA. Fused AdamW uses betas 0.9 and 0.95,
decay 0.05, clipping at 1, 60 updates of warmup to 0.002, then
cosine decay to 0.0002. No per-arm tuning. Train 1,200 updates
of 8 × 2,048 on 19,660,800 targets per fit. All seven arms receive
identical draws within a seed. Reverse arm order on the second seed.
Two starts share one held set. The packed variants share initial
weights per seed. Dense and Small differ in shape and initialization.

Use [F22's hashed shards](../dev/tiny_experts.py) of TinyStories.
Train on permuted target blocks in data02. Evaluate on the first
524,288 next bytes of data00 after stripping stories and joining
them with blank lines. Exact 2,048-byte target blocks were disjoint.
Some contexts cross story boundaries. No document-level novelty claim.

Lower bits per byte are better. Edge includes the first 16 input
positions in each 128-byte block. These positions can suffer from
loss of local context.

| Model | Parameters | Seed 1431 | Seed 1432 | Edge 1431 | Edge 1432 |
|---|---:|---:|---:|---:|---:|
| Byte bigram, add 0.5 | — | 3.30018 | 3.30030 | — | — |
| Dense | 3,215,872 | 2.36410 | 2.74980 | 2.39637 | 2.77818 |
| Small, dense width 192 | 1,822,080 | 2.73484 | 2.76538 | 2.75729 | 2.78738 |
| Tree, full projections | 3,215,872 | 2.11334 | 2.26271 | 2.25851 | 2.37848 |
| Fixed groups | 1,643,008 | 2.46956 | 2.34177 | 2.56941 | 2.48715 |
| Random regrouping | 1,643,008 | 2.38399 | 2.01007 | 2.42714 | 2.18700 |
| Local, crossed groups | 1,643,008 | 2.21757 | 1.95878 | 2.33782 | 2.13943 |
| **Cross** | **1,643,008** | **2.24379** | **1.98799** | **2.35328** | **2.17294** |

Cross beat the bigram, stayed inside the +0.20 margin against
Dense and beat Fixed and Random on both seeds. The narrowest win
against Random was 0.02208 bits. Only one random permutation was
used. Cross has 48.91% fewer trainable parameters than Dense.

**The hierarchy did little for these stories.** Local zeroes
the remote slots while keeping the same packed layout. It did
slightly better on both starts. Erasing the remote slots of
trained Cross gave 2.24300 and 1.98817, changes below 0.001.
The language results show that this model learns at this budget.
They cannot establish a need for distant summaries or superiority
after convergence. Dense was still improving and the runs had
large seed differences. Samples from [1431](/home/user/data/research/llm-fundamentals/exp_00143/sample-1431.txt)
and [1432](/home/user/data/research/llm-fundamentals/exp_00143/sample-1432.txt)
at temperature 0.8 show fragments of stories with frequent errors.

## Does the long path work when it matters?

Train separate models from scratch for 240 updates at 0.001.
Use uppercase random filler, one full 128-byte block repeating a
digit 0–7 and an eight-way prediction at byte 2,048. All eight
classes share the same filler in each set. The digit block is
equally often in positions 1, 5 and 9 of 16. A four-layer Local
model can reach only the final five blocks. The suffix is identical
across alternatives. Held results count 64 fresh fillers × 8
answers per distance, at the fixed endpoint.

| Model | Seed | Block 1 /512 | Block 5 /512 | Block 9 /512 |
|---|---:|---:|---:|---:|
| Dense | both | 512 | 512 | 512 |
| Local | both | 64 | 64 | 64 |
| Cross | 1431 | 512 | 512 | 512 |
| Cross | 1432 | 512 | 504 | 498 |
| Cross with remote means erased | both | 64 | 64 | 64 |

The lowest Cross accuracy was 97.27%, above the 90% criterion.
The intervention reduced all six scores to exactly 12.5%.
This tests a strong repeated signal. It leaves isolated cues,
distractors and retrieval in natural prose unresolved. The text
checkpoints never received the digit training.

## Time on one RTX 4090

Median milliseconds for a complete update, including forward,
cross-entropy, backward, gradient clipping and AdamW. Lower is
better. Use the first seed's trained weights, fresh optimizers and
identical random device inputs per shape. Discard these timing
updates. Shuffle arm order at each size. After four warmups,
synchronize at the end of each of five batches of 2–8 iterations.
Timing excludes data transfer, validation and startup. No compiled
graphs or specialized sparse kernels. All arms use the fused
attention backend. See [measurement code](../dev/crossed_run.py).

| Batch × T | Dense | Small | Tree | Local | Cross | Dense / Cross |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 512 | 10.53 | 10.60 | 14.51 | 12.81 | 15.18 | 0.69× |
| 1 × 1,024 | 10.49 | 10.61 | 14.63 | 12.81 | 15.13 | 0.69× |
| 1 × 2,048 | 10.42 | 10.61 | 14.54 | 12.87 | 15.26 | 0.68× |
| 1 × 4,096 | 10.63 | 10.77 | 14.68 | 12.99 | 15.36 | 0.69× |
| 1 × 8,192 | 10.52 | 10.64 | 14.57 | 12.81 | 15.16 | 0.69× |
| 1 × 16,384 | 19.95 | 17.32 | 14.69 | 12.90 | 15.18 | **1.31×** |
| 1 × 32,768 | 64.25 | 49.26 | 18.97 | 19.52 | 22.12 | **2.90×** |
| 8 × 2,048 | 10.60 | 10.68 | 14.60 | 12.92 | 15.24 | 0.70× |

The registered 1.2× threshold at 16,384 passed. At 32,768,
forward alone took 5.84 ms versus 20.08 ms Dense. Dense projections
with the same hierarchy (Tree) made updates even faster than Cross
at both long lengths. Credit most of the speed gain to the shorter
attention path. In the actual 2,048-byte language training runs,
including intermediate evaluations, Cross took 19.03 and 19.39 s.
Dense took 13.21 and 13.35 s.

Timing just the four BF16 projection products at 2,048 positions
gave Dense / packed ratios of 0.76×, 0.78×, 0.80× and 3.05×
for widths 256, 512, 1,024 and 2,048. These isolated tests omit
activation functions, attention and permutation. They cannot predict
the quality or speed of a wider complete learner.

## Checks and reproduction

[Setup](/home/user/data/research/llm-fundamentals/exp_00143/001_crossed/setup.json)
passed all seven requirements. On small FP64 examples the packed
maps and pooled attention agreed with explicit forward and gradient
calculations to within 9 × 10⁻¹⁶. Changing future bytes left all
earlier GPU logits unchanged at the tested cuts. The [independent
verifier](../dev/verify_crossed.py) recomputed held data, scores,
interventions, counts and timing decisions. It reused the GPU model
for inference and separately rebuilt the first held window on CPU
for each architecture. The largest FP64 logit difference was below
5 × 10⁻¹³. Timing verification checks recorded samples.

The [incremental decoder](../dev/crossed_decode.py) stores the
previous and current blocks plus cumulative K/V means for completed
blocks. This requires O(D(B + T/B + log T)) cached K/V storage per
layer. It recomputes summaries once per block. With the first Cross
checkpoint, serial and parallel FP64 logits agreed within 4 × 10⁻¹⁴
at lengths 128, 384 and 2,048. No decoding speed claim.

Use the LLM environment, local TinyStories shards and a GPU with
BF16 and Flash SDPA support. This run used PyTorch 2.10.0+cu128 on
PCI-order device 1. Use a fresh output folder for a new run. The
scripts skip complete individual fits on resume and refuse to
replace the timing record. Keep the same source and environment.
GPU reductions can vary.

```sh
cd llm-fundamentals/00143-crossed
out=$(mktemp -d)/001_crossed
make preflight OUT="$out"
# Inspect setup.json and register the checks if running a new campaign.
make run verify page sample OUT="$out"
```

To generate from an existing local checkpoint, run `make sample`
or use `../dev/venv/bin/python ../dev/crossed_decode.py --help`.
The reference archive contains both seeds, all 20 checkpoints and
[checksums](/home/user/data/research/llm-fundamentals/exp_00143/results.sha256).
The closed exam remained sealed.

**Next decision.** Keep dense attention as the short-context speed
reference. Compare a single remote cue against repeated cues with
controlled distractors. If mean pooling loses rare details, test
a bounded second lookup into a selected block and charge routing
time. Keep a matched local-only control.
