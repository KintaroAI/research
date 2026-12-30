# F397 · Restore unit length before decoding

**Negative** · [Plan](../tasks/00385-subword-unitread.md)
· [Gates](../tasks/00385-subword-unitread.json)
· [Readout](../dev/unitread_length.py)
· [Study](../dev/subword_unitread.py) · [Tests](../dev/test_subword_unitread.py)
· [CPU audit](../dev/audit397.py) · Source `8f75792d` · `exp/00397`

**Restoring unit length left 101 whole answers, down from 102.**
The hidden-only head in [F393](../00393-subword-repairloss/README.md)
had a mean slot length of 19.30 and a mean cosine of .9725 to
the target. Individual subword accuracy gained just 0.202
percentage points after normalization. In a separate control,
artificially stretching the original message lost 1,820 whole
answers and undoing the stretch recovered a net 1,800. The
decoder does care about scale. The particular information
lost under the hidden-only objective persisted at unit length.

## Read the same stored history twice

Each of 8,192 open TinyStories records had one 192-byte root
from [F357](../00357-subword-bitdepth/README.md). The
[F381](../00381-subword-traverse/README.md) reader followed
one path for each supplied eight-subword quote. We measured
the following eight subwords. All 65,536 queries counted,
including repeated phrases. The reader found 63,862 addresses.
A joint hit requires the right address and all eight subwords.

Each row compares a frozen head against itself. The left
value is the original, the right after independently normalizing
the two 256-component decoder inputs in FP32 and rounding to
FP16. Gains and losses count individual joint answers.
Amplified is the original message stretched by a factor of 19.3
and rounded, with the same normalization procedure to undo it.

| Routed | Mean length before | Joint hits | Gains / losses | Answer IDs |
|---|---:|---:|---:|---:|
| Unchanged | 1.000 | 8,022 → 8,022 | +0 / −0 | 71.449% → 71.449% |
| Text | 1.050 | 9,553 → 9,564 | +155 / −144 | 73.458% → 73.439% |
| Blend | 1.293 | 9,048 → 9,058 | +160 / −150 | 72.870% → 72.876% |
| Wrong | 1.935 | 9,013 → 8,995 | +202 / −220 | 72.799% → 72.782% |
| Latent | 19.300 | 102 → 101 | +17 / −18 | 43.168% → 43.370% |
| Amplified | 19.300 | 6,202 → 8,002 | +2,789 / −989 | 69.015% → 71.449% |

With the answer location supplied, all routing errors disappear.

| Supplied address | Mean length before | Whole answers | Gains / losses | Answer IDs |
|---|---:|---:|---:|---:|
| Unchanged | 1.000 | 8,212 → 8,212 | +0 / −0 | 73.217% → 73.217% |
| Text | 1.050 | 9,784 → 9,796 | +159 / −147 | 75.278% → 75.259% |
| Blend | 1.292 | 9,265 → 9,277 | +162 / −150 | 74.677% → 74.684% |
| Wrong | 1.934 | 9,227 → 9,210 | +207 / −224 | 74.607% → 74.591% |
| Latent | 19.302 | 102 → 101 | +17 / −18 | 44.226% → 44.435% |
| Amplified | 19.300 | 6,346 → 8,194 | +2,862 / −1,014 | 70.727% → 73.217% |

## How much of the gap remains?

Half-recovery compares normalized Latent with the midpoint of
original Latent and Unchanged. Both lower bounds had to exceed
zero. The other contrasts are diagnostic. Each interval uses
5,000 paired resamples of whole stories with seed 3971. Values
are differences in percentage points on the routed reads.

| Contrast | Joint, 95% interval | Answer IDs, 95% interval |
|---|---:|---:|
| Half-recovery margin | -6.044 [-6.185, -5.905] | -13.939 [-14.018, -13.857] |
| Normalized Blend minus normalized Text | -0.772 [-0.937, -0.600] | -0.562 [-0.620, -0.507] |
| Unchanged after minus before | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Text after minus before | +0.017 [-0.037, +0.067] | -0.019 [-0.036, -0.002] |
| Blend after minus before | +0.015 [-0.037, +0.064] | +0.006 [-0.012, +0.023] |
| Wrong after minus before | -0.027 [-0.090, +0.035] | -0.018 [-0.036, +0.002] |
| Latent after minus before | -0.002 [-0.018, +0.017] | +0.202 [+0.159, +0.245] |
| Amplified after minus before | +2.747 [+2.563, +2.931] | +2.434 [+2.363, +2.503] |

## What this isolates

Text optimized the decoded subwords. Latent optimized hidden
cosine alone. Blend added the matching hidden target to Text.
Wrong used an unrelated hidden target as a control. The
[F387](../00387-subword-sidecue/README.md) Blend head and the
F393 heads use the supplied quote and recovered tree messages.
No head received the oracle hidden target during these reads.

There was no new training. The original stop applied after
Latent lost over 20 points of pilot ID accuracy at both 2k and
4k. Its checkpoint had 4,000 updates over 7.2 seconds. Text,
Wrong and Blend had 16,384 over 69.3, 59.9 and 52.8 seconds
respectively on shared hardware. The length test applies only
to those endpoints. It cannot tell whether longer training,
normalization during training or a different target could
retain the missing words. The factor 19.3 came from F393 and
the open panel has seen several design iterations. These
estimates describe one start. The closed exam stayed sealed.

## Verification and reproduction

The 512-story pilot recovered the archived addresses and
all five sets of supplied-address words, including six Latent
whole answers. Undoing amplification agreed with normalized
Unchanged on 99.286% of supplied-address pilot IDs, above the
99% gate. On the report records, the largest normalized slot
length error was .000258 and every head's mean cosine to its
own unnormalized input exceeded .99999997. Every original
prediction matched the archived read. Four unit tests and
both shared suites passed. A fresh run reproduced all 24 reads
and the CPU audit checked slot measurements, answers, changes,
intervals and the negative decision.

Use the [Makefile](Makefile) with F257, F348, F357, F381,
F387 and F393 on an RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Inspect `$OUT/setup.json` against the [gates](../tasks/00385-subword-unitread.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The two files match byte for byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00397/001_unitread/verified.json).
