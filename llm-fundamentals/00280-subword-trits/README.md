# F280 · Can 64 subwords survive a root smaller than tightly packed IDs?

**Complete · Both below target** · [Plan](../tasks/00268-subword-trits.md)
· [Training](../dev/subword_trits.py) · [Wire](../dev/trit_wire.py)
· [Tests](../dev/test_subword_trits.py) · [Audit](../dev/audit280.py)
· Source `2a39adf4` · `exp/00280`
· [Data](/home/user/data/research/llm-fundamentals/exp_00280/001_trits/verified.json)

**Reducing a 112-byte fixed-width text record to a 96-byte learned
root lost roughly nine of its 64 subwords.** Spending another seven
bytes for ternary fields added 0.49 percentage points [0.27, 0.69].
The more accurate option restored just 11 of 2,048 passages exactly.

## Same start and source order

Start [F263 Mean](../00263-subword-recursion/README.md) afresh per
treatment. Keep the original FP16 values inside the tree. At the
root transmit 512 rounded components from step one and propagate
an identity surrogate gradient. Decode by predicting two children
per parent with no true children or scales available. Hybrid
interleaves one-bit signs and two-bit levels. Trit packs five ternary
digits per byte, with a partially filled final byte. Each arm got
40,000 updates. Test on 2,048 open blocks. No checkpoint selection.

| Method | Bytes | Before training | Trained ID | Bits per ID | Exact leaf | Exact 64 |
|---|---:|---:|---:|---:|---:|---:|
| F270 Sign | 64 | 10.05% | 69.86% | 1.845 | 13.70% | 0 |
| Hybrid | 96 | 16.55% | 85.45% | 0.880 | 37.82% | 6 |
| Trit | 103 | 22.87% | 85.94% | 0.861 | 38.99% | 11 |
| F270 Two | 128 | 36.35% | 91.78% | 0.540 | 57.71% | 82 |

Bits per ID measures decoder loss. These include the
[F270](../00270-subword-binary/README.md) report references. Two
also ramped in its quantizer. Hybrid gained 15.59 points [15.32,
15.87] over Sign. Trit gained 16.08 [15.79, 16.36]. Neither reached
90% or came within five points of the original 98.28%. All intervals
resample whole passages 5,000 times with the same seeds as F270.

## Did the root collapse?

| Arm | Direct leaf | Same model with FP16 root | Donor | Replace left | Replace right | Range by position |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 99.15% | 95.16% | 1.41% | 43.31% | 43.45% | 82.18–87.40% |
| Trit | 99.15% | 96.68% | 1.40% | 43.52% | 43.73% | 81.69–87.94% |

Both used 2,048 distinct packets. No field was constant. Summed
field entropies were 762.51 and 785.61 bits respectively. The reader
clearly used both slots. Distinct roots still often lost details.
Check the total file cost including repairs in [F282](../00282-subword-repair/README.md)
and the utility of the recovered context in [F287](../00287-subword-context/README.md).

## Reproduce

Use [Makefile](Makefile) with F257, F263, F270, PyTorch 2.10.0+cu128
and NumPy 2.4.2. Trit took 997 s and Hybrid 1,719 s on a shared
4090. The workload on that card changed during the comparison.
One start, closed exam sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00268-subword-trits.json) first.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five tests, both shared suites, packet and greedy replay with
independent unpacking, the second loss calculation and CPU recount passed.
