# F264 · How many discrete choices recover eight subwords?

**Complete · 12 bytes passed** · [Plan](../tasks/00252-subword-rate.md)
· [Model and training](../dev/subword_rate.py) · [Tests](../dev/test_subword_rate.py)
· [Recount](../dev/audit264.py) · Source `6b3db9d2` · `exp/00264`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00264/001_rate/verified.json)

**Eight discrete choices recovered 93.88% of the words and subword
pieces.** Of 16,384 eight-ID spans, 11,074 came back exactly.
The 12-byte packet is smaller than the 16 bytes used by the original
uint16 array and the 14 bytes needed by fixed-width 14-bit packing.
This narrow comparison excludes the model, dictionary and index.
It does not compete with entropy coding.

## One dictionary, three ways to use it

Start from the same seed 2591, 6,766,592 parameters, data order
and optimizer. Train each for 40,000 updates of 256 examples, with
a longer cosine schedule than [F262](../00262-subword-bits/README.md).
Use two 256-component request states and 4,096 dictionary rows.
Split the components of both the state and dictionary into G equal
groups. Choose a separate row per group by cosine. At G4 each
of the two positions therefore holds four 12-bit IDs. Pass the
reader gradient to both selected entries and requests and retain
F262's mild penalty for uneven soft usage.

| Groups | Bytes | Correct tokens | Whole spans | Bits per token | Replace first | Replace second | Replace both | Swap slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 | 3 | 53.17% | 6.62% | 3.338 | 20.76% | 20.82% | 1.74% | 1.20% |
| G2 | 6 | 73.31% | 20.75% | 1.769 | 31.11% | 32.15% | 1.60% | 1.06% |
| G4 | 12 | 93.88% | 67.59% | 0.453 | 43.93% | 46.12% | 1.51% | 0.90% |

Only G4 met the 90% token and 50% span gates. All passed the
donor, slot and maximum 5% concentration checks. None stopped
early. The 3090 recorded 447, 485 and 499 training seconds,
respectively, with intermittent other jobs. The comparison varies
both grouping and bit rate, so it cannot assign the gain to just one.

### Collapse and identity

There were 15,829 distinct input spans. The largest packet share
was 0.403% for each model. The ceiling assigns the most frequent
observed span to each packet on this panel. It can greatly overstate
what a learned reader actually knows.

| Model | Rows used per group, either slot | Distinct packets | Packets with conflicting inputs | Empirical entropy in bits | Exact ceiling |
|---|---|---:|---:|---:|---:|
| G1 | 4,076 | 15,689 | 136 | 13.832 | 99.15% |
| G2 | 4,041 / 4,082 | 15,827 | 2 | 13.849 | 99.99% |
| G4 | 3,613 / 3,304 / 3,376 / 3,557 | 15,829 | 0 | 13.850 | 100% |

These entropies are sample-limited. At G4, the marginal entropies
for individual choices were around 11 bits out of 12. Having a unique
packet for each distinct input in this sample still left a third of
spans incorrectly decoded.

### Do nearby symbols preserve the same transfer?

Repeat the [F260](../00260-subword-events/README.md) test by comparing
the two concatenated vectors obtained from each actual packet.
The first two columns give half credit on ties. The last columns
require free recovery of the intended event.

| Model | Same name order | Opposite order | Direct event | Selected event, opposite order |
|---|---:|---:|---:|---:|
| G1 | 75.02% | 38.97% | 0% | 0% |
| G2 | 95.54% | 17.36% | 0% | 0% |
| G4 | 99.48% | 11.57% | 14.90% | 2.94% |

The higher-rate model became more reliable at retrieving the
matching order even when it described the wrong transfer. All three
also struggled to decode these controlled clauses directly. This
rules out a strong event-retrieval claim. Test whether the G4
alphabet can carry recursively predicted child packets next.

## Verification and reproduction

Reproduced 256 F262 decodes. All 4,096 IDs, group lookups,
source erasure, gradients and zero and positive updates passed.
Fresh loads reproduced choices and packets within the specified
loss tolerance. The CPU recount, local tests and shared suites
passed. This was one seed on the open data. The closed exam
stayed sealed.

Use the [Makefile](Makefile) with the archived F257 and F262 inputs
and F146 cache, PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CUDA_VISIBLE_DEVICES=0 CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Check the [setup gates](../tasks/00252-subword-rate.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
