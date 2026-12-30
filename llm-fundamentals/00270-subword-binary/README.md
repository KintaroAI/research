# F270 · Learning with a small root

**Complete · 64-byte target missed** · [Plan](../tasks/00258-subword-binary.md)
· [Model](../dev/subword_binary.py) · [Tests](../dev/test_subword_binary.py)
· [Audit](../dev/audit270.py) · Source `94b2f32f` · `exp/00270`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00270/001_binary/verified.json)

**Training through the 64-byte bottleneck raised recovery from
10.05% to 69.86% of subwords.** The two-bit arm reached 91.78% at
128 bytes, exactly the original uint16 payload. It restored 82 of
2,048 whole passages. Both 64-byte arms restored zero.

## What crossed the wire

Start three copies of [F263 Mean](../00263-subword-recursion/README.md)
with new optimizer state. At each merge two messages become one pair
of 256-wide normalized vectors. At 64 subwords save only the final
pair with the chosen rounding. Erase the sources, then predict the two
children recursively until the text reader can open eight leaves.
Intermediate edges stay FP16. Costs below cover the saved root.
A 10,000-item alphabet also permits 112-byte fixed-width source records.

Sign uses one bit per coordinate immediately. Ramp interpolates to
the same representation over 10k updates. Two uses that ramp and four
values per coordinate. In training a straight-through gradient
crosses the root rounding. Evaluation always uses actual packed bytes,
without the original root, intermediate messages or external scales.

| Reader | Bytes | Correct ID | Bits per target | Exact 8 | Exact 64 | Wrong root |
|---|---:|---:|---:|---:|---:|---:|
| F263 Mean | 1,024 | 98.28% | — | — | 49.95% | — |
| Frozen one-bit | 64 | 10.05% | — | — | — | — |
| Sign | 64 | 69.86% | 1.845 | 13.70% | 0 | 1.47% |
| Ramp | 64 | 69.75% | 1.868 | 13.05% | 0 | 1.45% |
| Frozen two-bit | 128 | 36.35% | — | — | — | — |
| Two | 128 | 91.78% | 0.540 | 57.71% | 4.00% | 1.38% |

Frozen comparisons use the exact [F266](../00266-subword-precision/README.md)
packets. Bits per target are decoder cross-entropy. Ramp minus Sign
was −0.11 points, 95% paired interval −0.35 to +0.14 over 5,000
whole-block resamples. This run gives little reason to prefer the ramp.
Two gained 55.43 points over frozen two-bit. It still fell 6.50 points
behind unmodified Mean and was too large for the primary test.
The 64-byte goal needed at least 90%, within five points of Mean and
30 points above a wrong packet. Both small arms passed the weaker
20-point improvement and donor tests.

## Where information was lost

| Reader | Direct leaf ID | Same weights, FP16 root | Replace first slot | Replace second | Position range |
|---|---:|---:|---:|---:|---:|
| Sign | 99.16% | 91.31% | 35.18% | 35.39% | 59.38–72.56% |
| Ramp | 99.11% | 91.72% | 35.15% | 35.33% | 60.11–72.85% |
| Two | 99.19% | 97.83% | 46.49% | 46.63% | 89.75–93.21% |

Both slots mattered. Allowing full precision again helped, though
the sign-trained models remained weaker than the original Mean.
All three produced 2,048 distinct packets. No bit was constant.
The sums of marginal entropies were 510.31, 510.86 and 1,022.12
bits. These sums cannot measure dependencies between coordinates
or prove that all details survived. One seed and reused report
passages limit inference.

## Reproduce

Use [Makefile](Makefile), F257, F263 and F266 archives, PyTorch
2.10.0+cu128 and NumPy 2.4.2. Each fit used 40k updates of 32
blocks with the same starts, peak rate 0.00015, seed 2701. Elapsed
times were 837, 841 and 844 seconds on a sometimes shared 4090.
The first preflight failed CUDA graph capture before training. A
fresh model for graph capture after the eager gradient probe fixed
it. The original log is preserved. The closed exam remained sealed.

```sh
export CUDA_VISIBLE_DEVICES=1 OUT=$(mktemp -d)
make test preflight
```

Check the [registered gates](../tasks/00258-subword-binary.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Shared suites, packed-byte replay, swapped slots, donor and gradient
checks, loss tolerance and CPU recount passed. Try intermediate
rates in [F280](../00280-subword-trits/README.md) and count the bytes
needed to restore every remaining error in [F282](../00282-subword-repair/README.md).
