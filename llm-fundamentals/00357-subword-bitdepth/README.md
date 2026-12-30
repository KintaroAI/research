# F357 · A pair of 128-ID messages below the packed byte count

**Complete · Three-bit accuracy target missed**
· [Plan](../tasks/00345-subword-bitdepth.md)
· [Study](../dev/subword_bitdepth.py)
· [Packing](../dev/bitdepth_wire.py)
· [Tests](../dev/test_subword_bitdepth.py)
· [Audit](../dev/audit357.py)
· Source `4c81671f` · `exp/00357`
· [Results](/home/user/data/research/llm-fundamentals/exp_00357/001_bitdepth/verified.json)

**Three-bit training recovered 76.04% of 256 subwords in 384 bytes.**
The matched control recovered 25.59% at the same precision. This
large gain still missed 90% and fell behind two older formats that
stored four shorter messages in the same bytes. A lossless Huffman
code also needed less space, **291.04 bytes per passage** on average.

## Train one precision and read another

Write new messages on the same 512 open report passages. Discard
the input and internal states before reading. Every entry is the
percentage of 131,072 positions with the right subword. All 512
records were distinct in every condition. No complete 128-ID half
or 256-ID passage was recovered in any of the eleven conditions.

| Root in training | Three-bit read, 384 B | Four-bit read, 512 B | FP16 read, 2,048 B |
|---|---:|---:|---:|
| Three bits | **76.04%** | 82.97% | 85.53% |
| Four bits | 70.33% | **84.53%** | 89.55% |
| FP16 control | 25.59% | 51.45% | **92.92%** |

The advantage at three bits was **50.44 points** [50.04, 50.84]
over the matched control. The four-bit comparison gave **33.08**
[32.76, 33.40]. Both gains held on all 512 passages. The control
retained high detail at FP16 but became sensitive to rounding late
in training. These gaps depend on the planned terminal checkpoint.

| Validation update | Three | FP16 control | Four |
|---:|---:|---:|---:|
| 0 | 25.27% | 25.27% | 25.27% |
| 500 | 65.02% | 40.36% | 59.41% |
| 2,000 | 64.92% | 54.17% | 62.09% |
| 5,000 | 68.36% | 53.44% | 64.63% |
| 10,000 | 69.37% | 52.20% | 66.91% |
| 20,000 | 73.82% | 43.12% | 69.93% |
| 30,000 | 75.73% | 24.96% | 70.79% |

Validation always reads three bits on 64 separate passages. All
three fits completed, in 931, 821 and 854 seconds respectively.
Other jobs overlapped. No throughput comparison.

## What survived

The table gives each reader's training and reading precision.
[F280 Hybrid](../00280-subword-trits/README.md) and
[F319 Learned](../00319-subword-tight/README.md) are frozen
historical models applied to these same positions. Both store four
96-byte messages with eight slots total. Both beat Three on every
passage at 384 bytes. The gap for Three was **−9.65 points**
[−9.91, −9.40] against Hybrid and **−10.75** [−10.99, −10.50]
against Learned. These comparisons change training and architecture.
They do not isolate the effect of depth. Intervals use 5,000 paired
resamples of whole passages with seed 3571.

| Train → read | Correct | Decoder bits/ID | Exact 64 / 2,048 | Top 100 | Other IDs | First / 3,930 | Donor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 → 3 | 76.04% | 1.534 | 0 | 89.16% | 51.56% | 843 | 1.55% |
| FP16 → 3 | 25.59% | 9.173 | 0 | 31.77% | 14.07% | 266 | 1.14% |
| 4 → 3 | 70.33% | 1.886 | 0 | 82.18% | 48.24% | 840 | 1.47% |
| Hybrid | 85.68% | 0.864 | 9 | 92.44% | 73.08% | 1,888 | 1.49% |
| Learned | 86.78% | 0.820 | 7 | 93.33% | 74.58% | 1,938 | 1.50% |
| 3 → 4 | 82.97% | 1.137 | 3 | 94.53% | 61.42% | 1,081 | 1.53% |
| FP16 → 4 | 51.45% | 3.940 | 0 | 59.93% | 35.63% | 749 | 1.35% |
| 4 → 4 | 84.53% | 1.002 | 2 | 94.94% | 65.13% | 1,253 | 1.52% |
| 3 → FP16 | 85.53% | 0.992 | 5 | 95.99% | 66.01% | 1,245 | 1.51% |
| FP16 → FP16 | 92.92% | 0.528 | 65 | 99.00% | 81.58% | 1,929 | 1.50% |
| 4 → FP16 | 89.55% | 0.738 | 25 | 97.95% | 73.88% | 1,554 | 1.50% |

First counts a distinct ID once on its first appearance. Exact 64
requires every ID in the quarter to match. Donor rotates records
by half the panel. Both the donor and positive lower bound checks
passed for Three. The absolute accuracy requirement failed.

## Actual file sizes

| Representation | Per 256 IDs | Stored payload | Model file | Total bytes |
|---|---:|---:|---:|---:|
| Huffman | 291.04 B | 149,015 | — | 149,015 |
| Fixed-strategy zlib | 425.70 B | 217,960 | — | 217,960 |
| Literal 14-bit IDs | 448 B | 229,376 | — | 229,376 |
| Three at three bits | 384 B | 196,608 | 27,088,177 | 27,284,785 |
| Hybrid | 384 B | 196,608 | 27,087,205 | 27,283,813 |
| Learned | 384 B | 196,608 | 27,089,625 | 27,286,233 |
| Four at four bits | 512 B | 262,144 | 27,088,125 | 27,350,269 |
| FP16 control at FP16 | 2,048 B | 1,048,576 | 27,090,649 | 28,139,225 |

All methods share the same tokenizer. Payload counts all bytes in the
serialized data, including record lengths and the 10,000-byte Huffman
codebook. Each variable record has a two-byte length. Each deflate
stream includes its zlib header and checksum. The training-unigram
Huffman records ranged from 252 to 308 bytes before amortizing the
book. The three lossless methods restored all IDs. The learned total
counts one checkpoint for the whole panel. Even ignoring weights,
Huffman saved 47,593 bytes over Three without losing any text. See
also [F282](../00282-subword-repair/README.md) for a different
panel with exact repairs and random-access offsets.

## Why two 128s

[F346](../00346-subword-fourbits/README.md) recovered 99.70% from
four 64-ID messages with four bits per component, costing 1,024
bytes. To spend fewer than the 448 bytes for 256 packed 14-bit IDs,
try two 128-ID messages at three bits. Each contains two vectors
of 256 scalars. Two roots together take 384 bytes without scale
or length fields. Their four vector slots require four expansion
steps to reach groups of eight IDs. All generated children still
cross at FP16.

Continue [F324 Random](../00324-subword-deepcopy/README.md) through
the 128-ID level. Remove the unused 256-ID depth row. Keep the
same Transformer, initial weights, five read losses, four detached
child targets and reset AdamW schedule across the three fits.
Only the precision of the saved root changes. Round normalized
components to eight equally spaced values including ±2.125/16 for
Three, or use [F266](../00266-subword-precision/README.md)'s four-bit
rounding for Four. Normalize each recovered vector separately.
Pass the gradient straight through the root. Control keeps FP16.

Each fit sees the same 240,000 [F257](../00257-subword-corpus/README.md)
training starts of 256 IDs, grouped in order as sixteen 128s per
update. Substitute eight positions per group of 64 with independent
uniform vocabulary draws. Of 7,680,000 draws, 7,679,268 changed the
ID. Copy the altered text. During evaluation all passages are clean.

## Qualification and verification

All 512 open report passages were distinct, with 85,317 top-100
positions, 45,755 other positions and 3,930 distinct IDs. Reproduced
the [F324](../00324-subword-deepcopy/README.md) FP16 and
[F343](../00343-subword-breadth/README.md) four-bit bytes and choices
before training. The initial 128 read scored 90.43% at FP16, 49.30%
at four bits and 25.19% at three bits. Independent CPU packing and
inverse, erased-source rotation, the exact training forward, identity
surrogate, end-to-end gradients and optimizer reset passed for the
registered channels.

The first preflight stopped before fitting. Rewriting the F319
archive on the 4090 reproduced just 95.78% of choices from the
3090, below the 99% gate. Reading the same archived packets on
the 4090 reached 99.43%. The original 86.55% accuracy was close
to the 86.58% from rewriting, despite different choices. Matching
each archive's GPU resolved this. The full rerun reproduced 100%
of F280 and F319 choices on their original panels. F319 stayed
on the 3090 during measurement and verification. All other models
used the 4090. The initial failure and diagnostic remain in the logs.

A fresh process reproduced all endpoint validation choices, stored
packets and predictions. Independent bit reductions differed by less
than 8e−15. CPU recovery of the draws, byte files, dictionary choices,
scores, intervals and verdict passed. Six study tests and the initial
and final repository suites passed. The closed exam stayed sealed.

This is one schedule on a reused TinyStories panel. The loss of
detail argues for testing shorter spans at the same prices. [F367](../00367-subword-shortbits/README.md)
keeps the starts and replacement stream fixed while comparing 64s and
128s at 384 and 512 bytes. Prediction utility remains a separate test.

## Reproduce

Use the [Makefile](Makefile) with archived inputs. Expose the
4090 first and the 3090 second. The second device is used only
for the frozen F319 comparison. For the recorded device order,

```sh
export OUT=$(mktemp -d) CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0
make test preflight
# Inspect setup.json against the registered gates before any authorized fit.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
