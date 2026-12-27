# F00027 · How small can a private language path be?

**Complete · 2026-12-27** · [Plan](../tasks/00014-private-path.md) · [Code](../dev/private_path.py) · [Tests](../dev/test_private_path.py) · [Makefile](Makefile)

**One of the three small paths met the quality limits. It needed 28.5% extra weights,
above our 10% budget.** The two smaller paths kept access to Shakespeare but learned
stories less well. The method separates the cost of adding a skill from the risk of
editing an old one.

[Compare training curves and readouts](/home/user/data/research/llm-fundamentals/exp_00027/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00027/summary.json)

## Method

Start with the [2,000 individual units](../00022-tiny-experts/README.md) after Shakespeare training.
Keep all 1,022,976 original parameters frozen. For every query/key/value, attention output and
feedforward projection add a pair of matrices to the new path. Multiply the input by the first,
multiply that lower-dimensional result by the second and add it to the original layer output.
The second matrix starts at zero so both paths initially agree exactly. The rank specifies the
number of intermediate coordinates in each pair. Embeddings, positional codes, biases and layer
normalization stay fixed. Compare with a separate fully trainable copy. Each path starts from
the same Shakespeare model and a fresh AdamW optimizer with 64 warmup steps to 0.001.

Use the next 2,048 batches of stories from the F00022 schedule. No old example is replayed.
All paths know the start of the new training phase. The new paths all cleared the step 512
learning check. Freeze them and combine each with the original using the
[F00025 two-probability rule](../00025-two-paths/README.md) on the same unseen source switches.
Scoring both networks costs two forward passes. The budget counts stored weights at inference,
excluding optimizer and temporary working memory.

## Scores in bits per byte

Lower is better. The original scored 2.4344 on Shakespeare and 3.1927 on stories. These
single-source probes cover 65,536 held-out targets each. **New path alone** shows the cost
of always reading the new version, even on the old corpus. The original branch stayed
bit-for-bit unchanged in every arm.

| New path | Extra parameters | Share of original | Shakespeare, new path alone | Stories, new path alone | Story gap to full |
|---|---:|---:|---:|---:|---:|
| Full copy | 1,022,976 | 100% | 4.3153 | 1.5170 | 0 |
| Rank 2 | 18,240 | 1.8% | 3.2817 | 2.1149 | +0.5979 |
| Rank 8 | 72,960 | 7.1% | 3.3426 | 1.8435 | +0.3265 |
| Rank 32 | 291,840 | 28.5% | 3.6534 | 1.6597 | +0.1427 |

The next table uses separate mixed streams of 32,768 targets per corpus, with typical
visits of 512 bytes. Each row combines both paths causally, including all transition costs.

| Path | Shakespeare first · Shakespeare | Shakespeare first · stories | Stories first · Shakespeare | Stories first · stories |
|---|---:|---:|---:|---:|
| Full copy | 2.6097 | 1.5355 | 2.6104 | 1.5357 |
| Rank 2 | 2.6112 | 2.1101 | 2.6123 | 2.1164 |
| Rank 8 | 2.6111 | 1.8388 | 2.6130 | 1.8394 |
| Rank 32 | 2.6096 | 1.6619 | 2.6108 | 1.6667 |

The largest excess on Shakespeare relative to reading the old model on the same mixed inputs
was under 0.008 BPB. Rank 32 also stayed within 0.15 of the full-copy control on stories in
both orders and on its own. Short switches still cost more. On 32-byte visits starting with
Shakespeare, rank 32 gave 3.1112 BPB on Shakespeare against 3.0134 for the original. The
0.03 tolerance was specific to the 512-byte condition.

## Next and reproduction

Test whether giving the new path its own tied byte embedding can meet the budget.
The current negative result on smaller ranks holds for this one seed and training length.
It does not establish a lower bound. Automatic allocation and safe continued training remain open.

With the F00022 archive and corpus files available, run
`make test run verify page OUT=/tmp/private27` here in the fundamentals environment on a CUDA host.
We verified the starting predictions and frozen weights, restored only the extra tensors
over a clean parent, and recomputed both endpoints and all eight mixed or pure streams per arm.
The tests cover causal prediction, branch isolation, gradients and exact model reconstruction.

### Follow-up check

[The F00030 audit](../00030-time-or-size/README.md#duplicate-passages) removed targets
within passages of at least 128 bytes also present in the training shards. All branch
quality and cost decisions held. The main tables above keep the original scores.
