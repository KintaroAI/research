# F284 · What does learning to search do to the tree?

**Complete · Search passed, retention failed** · [Plan](../tasks/00272-subword-adapt.md)
· [Writer](../dev/adapt_writer.py) · [Experiment](../dev/subword_adapt.py)
· [Tests](../dev/test_subword_adapt.py) · [Audit](../dev/audit284.py)
· Sources `5e7ef9f6`, `1103731b` · `exp/00284`
· [Results](/home/user/data/research/llm-fundamentals/exp_00284/001_adapt/verified.json)

**A synopsis-trained key picked the right story in 67.29% of hard
comparisons. The shared tree could then read only 0.58% of subwords
from its own new 64-ID packets.** It could identify the story,
but never selected and opened the right detail intact.

## Finding a related passage

Continue [F263 Mean](../00263-subword-recursion/README.md) under the
[F283](../00283-subword-bridge/README.md) contrastive objective. Change
the writer as well as the shared projection. The Transformer blocks
and vocabulary also serve the text reader. Keep expansion prompts and
word positions fixed. No reconstruction practice. Train three separate
copies for 8,192 updates with the same 256-way comparisons and
[F281](../00281-subword-matched/README.md) batches. Pair each 64-ID
passage with a 16-ID next fragment, its supplied synopsis, or a
synopsis shifted by one among the other rows in the batch.

Search [F278](../00278-subword-expanded/README.md)'s 128 matched
and 512 random episodes. Give both directions equal weight. In the
hard two-way test candidates share a protagonist and have matched
lexical overlap within the panel rules. Frozen uses the F283 key.
Root uses the adapted writer without its projection. The remaining
columns use the adapted writer with projection.

| Training | Frozen pair | Root pair | Key pair | Hard four | Random four |
|---|---:|---:|---:|---:|---:|
| Next | 53.03% | 54.49% | 56.64% | 52.15% | 83.50% |
| Synopsis | 59.67% | 63.87% | 67.29% | 66.99% | 98.75% |
| Shift | 49.71% | 50.49% | 51.56% | 24.12% | 27.15% |

Synopsis reached 66.41% forward and 68.16% backward on pairs.
Its 95% interval was 64.36–70.21%. The lead was 7.62 points
over the frozen key [4.20, 11.13], 6.25 over character trigrams
[2.54, 10.01], 5.47 over F258 contextual means [1.86, 9.08] and
10.64 over Next [6.93, 14.45]. Next alone still trailed trigrams.
All use 5,000 paired resamples of whole episodes. Every model used
512 distinct query and passage keys on the hard set. Shift keys
varied very little, with summed variance about 0.024 on both sides.
The most successful matching objective had explicit synopsis
supervision. This leaves open which concepts the model learned.

## Did old or new details survive?

Read 2,048 original F263 report blocks. Old/old recovered 98.28% of
tokens. Both columns involving a new writer use the unprojected,
serialized 1,024-byte root. No search key, child or text enters
the reader. Donor pairs an unrelated new root with the current target.

| Training | Old writer → new reader | New writer → old reader | New → new | Donor |
|---|---:|---:|---:|---:|
| Next | 17.68% | 1.86% | 1.75% | 0.72% |
| Synopsis | 14.41% | 0.96% | 0.58% | 0.45% |
| Shift | 1.13% | 0.44% | 0.15% | 0.15% |

On validation the current writer-reader pair started at 98.41%.
After 256 updates Next was at 7.81%, Synopsis 2.75% and Shift 33.92%.
The loss of detail did not require a good retrieval model. Search
and readback need separate tests. A frozen copy would retain the
original skill but costs another model. [F289](../00289-subword-preserve/README.md)
tests whether practicing restoration while learning can do both.

## Reproduce

Use [Makefile](Makefile), F257, F263, F276, F278, F281, F283,
PyTorch 2.10.0+cu128, tokenizers 0.22.2 and NumPy 2.4.2.
On the shared 4090 Next, Synopsis and Shift took 1,054, 797 and
492 seconds respectively under different concurrent workloads.
One seed, reused open probes. Closed exam sealed.

The initial preflight found that changing the number of rows in
BF16 matrix multiplication changed the actual bytes of stored
messages. Repeating F276's 32-row writer batches at each height
matched exactly. Restarted before training, still contrasting all
256 pairs together. The original failed check is in the data folder.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Confirm [requirements](../tasks/00272-subword-adapt.json) first.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four CPU tests, both shared suites, the first projection update,
fresh evaluation and independent recount of search, opening,
reader combinations and decisions passed.
