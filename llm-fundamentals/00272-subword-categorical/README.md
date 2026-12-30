# F272 · Recursively predicting hard child symbols

**Complete · Negative at 10k stop** · [Plan](../tasks/00260-subword-categorical.md)
· [Model](../dev/subword_categorical.py) · [Tests](../dev/test_subword_categorical.py)
· [CPU audit](../dev/audit272.py) · Source `66722868` · `exp/00272`
· [Verified outputs](/home/user/data/research/llm-fundamentals/exp_00272/001_categorical/verified.json)

**Teaching the parent damaged the existing leaf.** On the same
report rows, a leaf fell from 93.90% correct tokens to 29.45%.
From a single root covering 64 tokens only 12.45% survived. All
2,048 root packets remained distinct. This was a loss of usable
information despite varied IDs.

## Setup and stop

Start with [F264 G4](../00264-subword-rate/README.md) and add
the levels and expansion queries of [F263](../00263-subword-recursion/README.md).
One shared four-layer Transformer and one grouped code table
handle every step, including reading the original leaf. A 12-byte
message contains two positions of four 12-bit choices each. Merge
two messages into one. To expand, predict sixteen hard IDs and pass
only their selected vectors to the next step. Train through each
choice with a straight-through gradient. Penalize text error from
each depth, mistakes predicting direct child IDs and uneven use of
the dictionary. Every layer can change, including the alphabet.

| Validation update | 8 IDs | 16 IDs | 32 IDs | 64 IDs |
|---|---:|---:|---:|---:|
| 0 | 93.80% | 1.82% | 1.26% | 1.21% |
| 500 | 35.58% | 7.10% | 6.89% | 6.88% |
| 2000 | 14.31% | 9.42% | 8.02% | 7.19% |
| 5000 | 20.89% | 16.25% | 13.11% | 9.23% |
| 10000 | 29.02% | 22.55% | 16.92% | 11.79% |

Both the 5k and 10k validation checks were below 70% at the leaf.
Stop at 10k as planned, without selecting the best checkpoint.
New seed 2721 for added parameters and batches, 32 blocks per
update, AdamW peaking at 0.00015 with a 1k warmup and scheduled
30k cosine decay. The partly shared 3090 took 567 seconds.

## Held-out reconstruction

Copy keeps one real leaf packet and repeats its decoded text.
Default uses the decoded leaf at its position and guesses the most
common training ID elsewhere. Both average over all retained leaf
positions. Both use the terminal leaf reader. The final column is
an **additional post hoc** default using the untouched G4 leaf
instead. This gives a stronger same-rate reference.

| IDs | Correct | Donor | Copy | Default | Intact leaves | Whole span | Bits per ID | Packets | Top share | Starting default |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 29.45% | 2.94% | 29.45% | 29.45% | 2.09% | 2.09% | 5.742 | 15,322 | 0.403% | 93.90% |
| 16 | 23.14% | 3.29% | 16.05% | 18.32% | 1.40% | 0.00% | 6.373 | 8,105 | 0.122% | 50.55% |
| 32 | 17.89% | 3.56% | 9.55% | 12.76% | 0.77% | 0.00% | 6.991 | 4,095 | 0.049% | 28.88% |
| 64 | 12.45% | 3.85% | 6.24% | 9.98% | 0.32% | 0.00% | 7.710 | 2,048 | 0.049% | 18.04% |

The starting default uses (93.8995% + (m − 1) × 7.20291%) / m
for m leaves. It beats the trained tree at every higher level.
At 64 IDs the donor gap is also below ten points. Every preclip
gradient norm exceeded one (minimum 40.49, median 175.39).
This suggests checking optimization and target stability separately.

## How many of the child choices survived?

| Start → child | Correct IDs | Intact child | Both children | Cosine | Position mode | Copy one child twice |
|---|---:|---:|---:|---:|---:|---:|
| 16 → 8 | 32.066% | 0.043% | 0.000% | 0.538 | 2.34% | 50.62% |
| 32 → 8 | 13.394% | 0.012% | 0.000% | 0.381 | 2.34% | 50.62% |
| 32 → 16 | 28.682% | 0.000% | 0.000% | 0.515 | 2.55% | 50.61% |
| 64 → 8 | 5.889% | 0.000% | 0.000% | 0.291 | 2.34% | 50.62% |
| 64 → 16 | 9.328% | 0.000% | 0.000% | 0.341 | 2.55% | 50.61% |
| 64 → 32 | 22.830% | 0.000% | 0.000% | 0.478 | 2.11% | 50.36% |

One-step message predictions beat the position-only modes, which
use the most frequent observed ID at each field in this panel.
None beat copying a single child twice. This latter control is
local to each expansion. Free descent from 64 to eight retained
less than 6% of the symbols.

The eight fields used effective alphabets of 165–195 at the
leaves, 162–180 at 16, 197–278 at 32 and 217–447 at 64, using
two to the power of each field's entropy in bits. There are
4,096 possible choices per field. Distinct packets obscured
concentration within individual fields.

## Verification and limits

The initial setup attempt revealed nearly identical G4 component
vectors. When asking the FP32 lookup to select its own row from
a normalized vector, 0, 63, 153 and 62 rows respectively selected
another index. The number with another direction of cosine above
0.999999 was 52, 172, 222 and 130. Before training we verified
that production choices matched F264 exactly and independently
checked every self-match in FP64. All passed. No IDs were merged.
The training and report reader always use the actual hard choices.

Five tests, all gates, the two shared suites, isolated decoding
from hard packets and CPU recount passed. Reloaded choices and
all child paths agreed. Loss differences were under 1e−12 bits.
One seed with a shared writer, reader and changing table cannot
identify which updates caused the loss. Next, keep G4 and its
alphabet fixed while training upper layers. No closed exam.

## Reproduce

Use the [Makefile](Makefile) with archived F257 and F264 inputs,
PCI device 0, PyTorch 2.10.0+cu128 and NumPy 2.4.2.

```sh
export CUDA_VISIBLE_DEVICES=0
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered gates](../tasks/00260-subword-categorical.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
