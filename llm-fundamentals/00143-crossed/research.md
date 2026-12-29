# Efficient Transformers · Reading notes for F143 and C113

**28 December 2026.** How can one learner get cheaper as the sequence grows,
or as we add channels? These are different questions. The comparisons below
informed the [text experiment](README.md) and the [patch experiment](../../column/00113-patch-logic/README.md).
The papers' performance measurements belong to their own settings.

## Which earlier tokens should a query read?

| Approach | How information moves | Implication for this lab |
|---|---|---|
| [Reformer](https://arxiv.org/abs/2001.04451) | Uses locality-sensitive hashing to group similar vectors for attention. | A principled version of sorting by similarity. In a causal learner, adding a future token must never change an earlier answer. Test bucket membership, packing and ties for that risk. |
| [H-Transformer-1D](https://arxiv.org/abs/2107.11906) | Represents distant interactions at a coarser resolution in a hierarchy. | Try pooled old keys and values first. Measure the information lost when a rare detail shares a summary with many distractors. |
| [Native Sparse Attention](https://arxiv.org/abs/2502.11089) | Combines coarse compression, selective fine-grained lookup and a local path. | Local order matters for spelling. A compressed path can suggest where to reopen precise attention. Count selection work too. |
| [PISA, September 2026](https://arxiv.org/abs/2609.31093) | Narrows a bounded candidate set across a pyramid of pooled keys. Its authors derive log-linear attention including routing. | A concrete follow-up if fixed means lose rare cues. Scanning every block to pick a few would reintroduce a quadratic term. |
| [Hierarchical tree indexer, October 2026](https://arxiv.org/abs/2610.42112) | Routes toward a subset of keys using a growing index tree. | Separate the cost of deciding what to inspect from the cost of reading the selected values. |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) | Reorganizes exact attention to reduce memory traffic and improve GPU utilization. | Benchmark against fused causal attention. Saving arithmetic can still lose time to extra intermediate arrays and small kernels. |

F143 uses deterministic distance ranges. No learned router, token sort or
all-pairs similarity search is required. Every older block contributes to
one summary. A query cannot directly select a particular byte inside it.

## Which features should a neuron read?

[ShuffleNet](https://arxiv.org/abs/1707.01083) interleaves grouped operations
and channel permutations in a convolutional network. [Butterfly Transform](https://arxiv.org/abs/1906.02256)
uses a staged connectivity pattern to obtain log-linear channel mixing.
[Pixelated Butterfly](https://arxiv.org/abs/2112.00029) explores hardware-friendly
structured sparse layers including Transformer attention and MLP projections.
A [2026 study of tree feedforward layers](https://arxiv.org/abs/2604.08565)
instead chooses a subset of units conditionally per token.

In this repository [F9](../00009-banded-fc-comparison/README.md) improved
validation loss in one contraction-only band, but
[the implementation](../dev/src/train_gpt2_fp32.cu) still used dense matrix
products. [F19](../00019-three-way-comparison/README.md) showed how an apparent
advantage could change under a different learning rate schedule.
F143 packs only the active weights and compares fixed, shuffled and crossed
groups with the same optimizer, positions and streams. With four channel
bundles, AB and CD followed by AC and BD gives each bundle a path to
each other bundle. This is a connectivity statement. Useful computation
still has to be learned.

## Spatial patches

[Neighborhood Attention Transformer](https://arxiv.org/abs/2204.07143)
shows a pixel-wise local attention option. Our [C113](../../column/00113-patch-logic/README.md)
asks a narrower question about communicating through a small exposed
plane. One shared local cell reads overlapping patches. The next cell
uses their messages to compare distant markers. Break a connection
while keeping real messages, and check whether performance falls.
