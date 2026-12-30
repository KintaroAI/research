# F372 · Can child messages learn an address for who did what?

**Blocked before training.** The [registered setup](../tasks/00360-subword-binding.md)
required perfect decoding of every child message. One Fresh sentence,
shown in each of two orders, changed on readback. The experiment
provides no evidence yet for or against learning actor alignment.

| Panel | Exact 8-ID children | Exact actor IDs | Exact repeated nouns |
|---|---:|---:|---:|
| Original | 512 / 512 | 512 | 512 |
| Fresh | 2,046 / 2,048 | 2,048 | 2,048 |
| Shift | 2,048 / 2,048 | 2,048 | 2,048 |

The frozen F332 Paired model read **“Bill fed a crane by the lake.”**
as **“Bill Bill a crane fun the lake.”** The two wrong IDs in that
sentence appeared twice, at child rows 2,216 and 2,221 counting from zero.
The actor and noun remained intact. The verb and preposition changed.
These rows share one template. Treating the two failures as independent
would overstate the evidence.

## What the checks established

The goal was to learn to align the two children of a passage using
artificial symbol pairs and no English labels. The proposed curriculum
excluded all 194 IDs used in the evaluation panels. The frozen model
already knew its vocabulary. The separate content keys, made by merging
two copies of each child message, reproduced all 512
[F368](../00368-subword-attachments/README.md) local keys exactly.
Reusing its supplied-actor centering and ordering reproduced 81.25%.
That number describes the earlier benchmark. No new head was fitted or
scored. No closed material was used.

First attempt `afa41aa8` stopped on the exact-read assertion. In
`f4905950` the preflight records the failed gate and saves the predictions
for inspection. It repeated all reads in original and shuffled batch
orders with identical outputs. A separate CPU audit checked the panel
construction, the projection, the original local keys, the failed child
rows and the ledger count. Seven tests passed. Campaign `tree2372`
closed on two failed reads, limit zero.

A separate design could test **alignment with intact actors and nouns**
and measure sensitivity to the remaining damage. Keep the two affected
orders and compare the result with one excluding their entire matched
group. The observed error makes a blanket claim of lossless recovery
inappropriate here.

## Reproduction

Use the [Makefile](Makefile), the F368 archive and its dependencies, and
the 3090. Setup evidence and predictions are in
`~/data/research/llm-fundamentals/exp_00372/001_binding/`. The expected
outputs are `setup.json` and `blocked.npz`. The run stops there.

```sh
export OUT=$(mktemp -d)
make test preflight audit
```
