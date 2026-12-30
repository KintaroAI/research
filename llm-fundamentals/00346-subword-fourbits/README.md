# F346 · Train through four bits at the 64-ID root

**Complete · Both pairs passed**
· [Plan](../tasks/00334-subword-fourbits.md)
· [Training and measurement](../dev/subword_fourbits.py)
· [Tests](../dev/test_subword_fourbits.py)
· [Audit](../dev/audit346.py)
· Source `41dbf71e` · `exp/00346`
· [Results](/home/user/data/research/llm-fundamentals/exp_00346/001_fourbits/verified.json)

**Four-bit training restored 98.78% of clean text, up from 92.04%
with the same training at FP16.** Both use four-bit packets at test.
A second pair, starting from a checkpoint that also copied random
substitutions and continuing that practice, reached **99.70%**.
That gave 276 intact passages out of 512. The readers recovered
only **3.47–3.50%** from the original writers' four-bit packets.
An archive would need a compatible reader or a migration.

## Fresh writes at a fixed 1,024 bytes

Take four consecutive 64-ID groups per 256-ID passage. Each group
writes two 256-component vectors, 256 packed bytes in all. The reader
gets those bytes and predicts each ID. Rotate packets by 256 passages
for the donor check. The earlier [F343](../00343-subword-breadth/README.md)
eight-bit reference instead writes two 128-ID groups and uses four
vector slots in total. Its exact span column counts 128s out of 1,024.
All other rows count exact 64s out of 2,048.

| Writer | Correct | Decoder bits/ID | Exact spans | Exact 256 | Top 100 | Other IDs | First / 3,930 | Donor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F343 Plain eight-bit | 91.68% | 0.664 | 2 | 0 | 98.86% | 78.28% | 1,613 | 1.49% |
| F343 Plain four-bit | 81.89% | 1.197 | 1 | 0 | 86.44% | 73.41% | 2,051 | 1.42% |
| F343 Random four-bit | 71.75% | 1.837 | 0 | 0 | 76.14% | 63.56% | 2,033 | 1.33% |
| Plain Control | 92.04% | 0.507 | 28 | 0 | 93.01% | 90.24% | 3,061 | 1.44% |
| Plain Four | **98.78%** | 0.150 | 1,213 | 89 | 99.89% | 96.70% | 3,168 | 1.48% |
| Random Control | 77.75% | 1.425 | 0 | 0 | 77.22% | 78.75% | 3,388 | 1.40% |
| Random Four | **99.70%** | 0.031 | 1,736 | 276 | 99.91% | 99.30% | 3,866 | 1.48% |

First counts each ID once, at its first appearance in the panel.
All 512 records remained distinct in every row. The decoder bits
column measures cross-entropy. Actual storage is still 1,024 bytes,
well above 448 bytes for lossless 14-bit IDs.

Plain Four gained **6.73 points** [6.56, 6.91] over Plain Control
and **7.10** [6.89, 7.32] over F343 Plain eight-bit. Random Four
gained **21.95** [21.67, 22.22] over Random Control and **8.02**
[7.77, 8.28] over the same F343 eight-bit reference. Every passage
improved against both corresponding comparisons in each pair.
Intervals use 5,000 paired resamples of whole 256-ID passages,
seed 3461. Both passed the two-point matched margin, positive
lower bounds and 30-point donor margin. Only the matched comparisons
isolate four-bit training. The two starting conditions differ in
both previous and continued training.

## What failed

Run the **same final reader** with fresh FP16 writes or the old
four-bit writes from F343, on the same text. Each FP16 row stores
4,096 bytes per passage. The old four-bit rows store 1,024.

| Reader | Fresh FP16 | Exact 256 | Old four-bit | Exact 256 |
|---|---:|---:|---:|---:|
| Plain Control | 99.09% | 137 | 0.76% | 0 |
| Plain Four | 99.01% | 127 | 3.47% | 0 |
| Random Control | 99.97% | 479 | 0.80% | 0 |
| Random Four | 99.94% | 454 | 3.50% | 0 |

The controls kept high detail at their training precision. Their
four-bit performance fell late in training. The validation rows
below show why the large endpoint deltas should be treated cautiously.
The report uses the scheduled endpoint in each case.

| Updates | Plain Control | Plain Four | Random Control | Random Four |
|---:|---:|---:|---:|---:|
| 0 | 81.86% | 81.86% | 71.88% | 71.88% |
| 500 | 90.48% | 94.70% | 85.64% | 95.11% |
| 2,000 | 93.79% | 94.08% | 92.03% | 95.00% |
| 5,000 | 94.04% | 95.65% | 93.71% | 96.48% |
| 10,000 | 95.17% | 96.45% | 95.89% | 97.80% |
| 16,000 | 97.15% | 98.00% | 94.56% | 99.08% |
| 24,000 | 91.88% | 98.66% | 78.42% | 99.69% |

## Training and checks

Continue [F324](../00324-subword-deepcopy/README.md) through 64
only, dropping two unused depth rows. Use eight [F257](../00257-subword-corpus/README.md)
training passages per update, grouped into 32 independent 64s.
Random selected eight distinct positions in each group and replaced
them with uniform vocabulary draws. Of 6,144,000 draws, 6,143,327
changed the ID. The altered text is the exact target. Four used
[F266](../00266-subword-precision/README.md)'s uniform scalar
quantizer at the root during training, with an identity surrogate
derivative. Control retained FP16. All other edges stayed FP16.
Both fits used the same 24,000 batches, starting weights and reset
AdamW state within each pair. No stop rule fired. Fits took 502–666 s
each on the 4090 with other work running. No throughput comparison.

All 512 open report rows were distinct. There were 85,317 top-100
positions and 45,755 others. The initial readers reproduced F324
FP16 and F343 four-bit bytes and choices exactly. Independent packing
and inverse, erased-source donor rotation, training forward, surrogate
and encoder/reader gradients, optimizer reset and one-update controls
passed. The first setup attempt kept eager diagnostic graph nodes
across CUDA graph capture and failed before fitting. Repeating setup
with freshly loaded copies for capture passed.

The fresh process reproduced weights' terminal validation, bytes,
choices and donor controls. Maximum absolute discrepancy in independent
bit costs was below 8e−15. CPU reconstruction of draws, packing,
scores, intervals and decisions passed, as did the five study tests
and repository suites. The closed exam stayed sealed.

This is one continuation schedule on the reused open TinyStories panel.
It measures copying. It leaves next-token utility, new domains, reader
compatibility over time and the value of a single 256-ID root unresolved.
The next price test is [F357](../00357-subword-bitdepth/README.md),
two 128s at three bits for 384 bytes, with actual lossless baselines.

## Reproduce

Use the [Makefile](Makefile) with the archived F257, F266, F324 and
F343 inputs. The plan above specifies the prerequisites and stop rules.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
# Inspect setup.json against the registered gates before any authorized fit.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
