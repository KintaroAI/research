# F287 · What is reconstruction worth to a language model?

**Complete · Useful history, efficiency target missed** · [Plan](../tasks/00275-subword-context.md)
· [Reader](../dev/subword_context.py) · [Comparison](../dev/context_utility.py)
· [Tests](../dev/test_subword_context.py) · [CPU audit](../dev/audit287.py)
· Sources `575deec0`, `e5974c4c` · `exp/00287`
· [Results](/home/user/data/research/llm-fundamentals/exp_00287/001_context/verified.json)

**Preserving the eight most recent subwords helped, but a simple
suffix still won at the same budget.** After a 96-byte learned root
and 14 bytes of exact recent context, predicting the next 16 subwords
cost 2.241 bits per ID. Keeping just the latest 62 subwords took 109
bytes and cost 2.083 bits. Lower is better.

## What the reader saw

Use the same 2,048 64-ID blocks and verified greedy decodes as
[F282](../00282-subword-repair/README.md) with no repairs. Append
the subsequent 16 true IDs from the report stream. At each position
give the frozen [F258](../00258-subword-dense/README.md) reader the
candidate history and all preceding true targets. The first target
measures the transition with no later information. This is a
teacher-forced forecast. Some windows cross story boundaries.

| History | Bytes | First ID bits | Mean bits | Top choice correct |
|---|---:|---:|---:|---:|
| Last 8 | 14 | 3.227 | 2.769 | 54.94% |
| Last 32 | 56 | 2.344 | 2.235 | 61.53% |
| Last 62 | 109 | 2.095 | 2.083 | 63.35% |
| Full 64 | 112 | 2.089 | 2.077 | 63.54% |
| Hybrid | 96 | 4.139 | 2.503 | 59.53% |
| Hybrid with last 8 exact | 110 | 2.336 | 2.241 | 61.92% |

At 110 bytes, add the exact tail by overwriting the final eight
decoded positions while still paying for the whole root. Compare
loss changes in bits per ID with 5,000 paired resamples of whole
cases. Negative means the hybrid with tail did better.

| Reference | Difference | 95% interval |
|---|---:|---:|
| Hybrid without exact tail | −0.262 | −0.285 to −0.240 |
| Exact tail alone | −0.528 | −0.548 to −0.507 |
| Swapped Hybrid with same tail | −1.367 | −1.405 to −1.330 |
| Last 62 | +0.158 | +0.145 to +0.172 |
| Full 64 | +0.164 | +0.151 to +0.178 |

The three intervention checks passed. The difference versus full
history exceeded the allowed 0.05 bits. Agreement with the full
reader rose from 84.30% to 89.79% after adding the exact tail.
The cheaper 62-ID suffix had 97.32% agreement.

## Other channels

| Root | Root bytes | Mean bits | With 14 extra bytes for last 8 |
|---|---:|---:|---:|
| Sign | 64 | 3.023 | 2.437 |
| Ramp | 64 | 3.010 | 2.439 |
| Trit | 103 | 2.506 | 2.239 |
| Two | 128 | 2.311 | 2.173 |
| Mean FP16 | 1,024 | 2.128 | 2.103 |

This comparison uses root storage, then restores the entire sequence
before attention. A separate [direct-input test](../00293-subword-prefix/README.md)
asks whether fewer positions can help without a text reconstruction.
The closed exam stayed sealed.

## Reproduce

Use [Makefile](Makefile) with F257, F258, F263, F266, F270 and F280,
a 4090, PyTorch 2.10.0+cu128 and NumPy 2.4.2. The initial shape
check stopped before measurement. A single slice selected batch rows.
The corrected selector keeps all rows and takes the last 16 positions.
A CPU regression test and the full-output alignment check cover it.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00275-subword-context.json) first.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five tests, both shared suites, fresh replay with an alternate
loss calculation, causal perturbations and CPU recount passed.
