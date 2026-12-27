# F00031 · An independent specialist under the same weight budget

**Stopped after 512 updates · 2026-12-27** · [Plan](../tasks/00018-small-specialist.md) · [Model](../dev/small_specialist.py) · [Tests](../dev/test_small_specialist.py) · [Makefile](Makefile)

**The small Transformer learned, then missed the first check by 0.0475 bits per byte.**
We stopped before any routing or retention test. This result concerns early speed only.

[Training curve](/home/user/data/research/llm-fundamentals/exp_00031/comparison.html) · [Checkpoints and scores](/home/user/data/research/llm-fundamentals/exp_00031/summary.json)

## Model and budget

The [earlier branch](../00030-time-or-size/README.md) spent 100,320 trainable weights adapting
a frozen Shakespeare Transformer. Use 99,392 for a complete independent Transformer instead.
It has two layers, two causal heads per layer, width 64, inner width 160, 128 positions and
a tied byte input and output table. Only TinyStories trains it. It starts from random weights.
The original Shakespeare checkpoint remains stored separately.

Use the same story batches and optimizer schedule as F00027, seed 2701, 64 warmup steps
to 0.001. The planned 512-step limit was 3.0 story bits per byte (BPB). Lower is better.
This compares different designs and training histories within similar storage budgets.

| Updates | Story BPB | Shakespeare BPB |
|---|---:|---:|
| 0 | 8.0087 | 8.0163 |
| 1 | 8.0044 | 8.0130 |
| 8 | 7.8318 | 7.8817 |
| 32 | 6.4179 | 6.6304 |
| 128 | 3.6094 | 4.4029 |
| 512 | 3.0475 | 4.4929 |

The 512 updates supplied 1,048,576 training targets. Both scores describe this small
network alone on 65,536 fixed probe targets each. All subsequent planned comparisons,
including the repeated-passage check for the two-model stream, were skipped. A separate
experiment will test a higher peak rate on the same initialization without changing the gate.

## Reproduction

Use the F00022, F00027, F00028 and F00030 archives and original raw data. From here run
`make test run verify page OUT=/tmp/small31` using the same CUDA venv. Five tests passed,
covering causality, dimensions, parameter count, loss and gradient flow. The verifier
reloaded all six checkpoints and matched every score and weight digest.
