# F367 · Equal bytes across shorter and deeper messages

**Complete · Matched comparisons passed, both absolute targets missed**
· [Plan](../tasks/00355-subword-shortbits.md)
· [Study](../dev/subword_shortbits.py)
· [Tests](../dev/test_subword_shortbits.py)
· [Audit](../dev/audit367.py)
· Source `861c3cb7` · `exp/00367`
· [Results](/home/user/data/research/llm-fundamentals/exp_00367/001_shortbits/verified.json)

**Shorter spans gained 5.70 and 6.21 percentage points at fixed
storage.** Splitting 256 IDs into four 64s instead of two 128s
helped most outside the 100 commonest IDs. It still took 512 bytes
to recover 90.75%. Older fits copied more at both prices, and exact
Huffman coding needed only 291.04 bytes on average.

## Same weight source and ordered inputs

| Bytes | Two 128s | Four 64s | Difference in points [95% interval] | Improved / worse passages |
|---:|---:|---:|---:|---:|
| 384 | Three 76.04% | Hybrid 81.74% | +5.70 [5.45, 5.96] | 500 / 9 |
| 512 | Four 84.53% | Two 90.75% | +6.21 [5.99, 6.44] | 506 / 4 |

Both passed the two-point minimum, positive lower bound and
30-point donor margin. Neither met the secondary accuracy target
of 90% at 384 bytes or 95% at 512. The 95% intervals resample
whole 256-ID passages 5,000 times, seed 3571. They describe
variation across this reused open panel under one training schedule.

## Which details survived?

First counts a distinct subword once at its first appearance.
Other IDs include every position outside the top 100 by training
frequency. Donor replaces each record with the record half a panel
away. Exact 64 requires every subword in the group to match.

| Reader and storage | Correct | Decoder bits/ID | Exact 64 / 2,048 | Top 100 | Other IDs | First / 3,930 | Donor |
|---|---:|---:|---:|---:|---:|---:|---:|
| F357 Three · 384 B | 76.04% | 1.534 | 0 | 89.16% | 51.56% | 843 | 1.55% |
| Hybrid · 384 B | **81.74%** | 1.063 | 2 | 89.62% | 67.04% | 1,847 | 1.50% |
| F280 Hybrid · 384 B | 85.68% | 0.864 | 9 | 92.44% | 73.08% | 1,888 | 1.49% |
| F319 Learned · 384 B | 86.78% | 0.820 | 7 | 93.33% | 74.58% | 1,938 | 1.50% |
| F357 Four · 512 B | 84.53% | 1.002 | 2 | 94.94% | 65.13% | 1,253 | 1.52% |
| Two · 512 B | **90.75%** | 0.534 | 34 | 95.03% | 82.76% | 2,760 | 1.48% |
| F270 Two · 512 B | 91.83% | 0.530 | 93 | 95.99% | 84.07% | 2,461 | 1.50% |

At 384 bytes, Hybrid trailed F280 by **3.95 points** [3.69, 4.21]
and [F319](../00319-subword-tight/README.md) by **5.05** [4.78,
5.31]. Two trailed F270 by **1.08** [0.88, 1.28] while preserving
299 more distinct IDs at first appearance. Earlier training histories,
lengths and starting weights differ. F270 also introduced rounding
gradually. The new comparisons do not isolate these differences.
No compact record restored all 256 IDs. F270 got two complete
128-ID halves out of 1,024. All other compact conditions got zero.

## What changed

[F357](../00357-subword-bitdepth/README.md) saved two messages
of 128 IDs. Halving the span to 64 gives four messages with eight
vector slots total. To hold the byte count constant, halve the
average precision per scalar. Hybrid alternates one- and two-bit
fields using [F280](../00280-subword-trits/README.md)'s format.
Two uses [F266](../00266-subword-precision/README.md)'s four
rounding levels. In both cases use that precision from the first
update, with an identity surrogate gradient. Other edges remain FP16.

Both studies continue [F324 Random](../00324-subword-deepcopy/README.md)
using the same shared weights, optimizer settings, ordered training
passages, replacements and learning rates. For every group of 64
IDs, replace eight distinct positions with uniform vocabulary draws.
The altered text is the target. Validation and evaluation use clean
text. The shorter variant drops one merge and one expansion along
each path. It averages four read losses and three immediate child
errors in place of F357's five and four. This compares the designs
as a whole. It cannot attribute differences to one operation.

Even with no model cost, F357's lossless training-unigram Huffman
code took only **291.04 bytes** per record on this same panel,
including its codebook. A 14-bit literal record takes 448 bytes.
Neither learned budget is competitive with Huffman for storing
text alone. Whether imperfect details still help the language model
is a separate test in [F374](../00374-subword-usefulbits/README.md).

## Alternative readouts and validation

Keep the weights fixed after training. Open fresh records through
each of the two packing schemes. Each format transmits a different
set of values to the reader. Extra bits alone did little for Hybrid.

| Training | 384 B Hybrid | 512 B Two | 4,096 B FP16 | Exact 256 at FP16 / 512 |
|---|---:|---:|---:|---:|
| Hybrid | 81.74% | 81.16% | 94.91% | 0 |
| Two | 67.63% | 90.75% | 99.01% | 87 |
| F270 Two | — | 91.83% | 97.88% | 24 |

All 512 records differed in each compact condition. In Hybrid,
replacing just the left slot gave 1.55% correct on the left 32
subwords and 81.59% on the right. Replacing the right slot gave
81.80% and 1.45%. The corresponding Two results were 1.52% and
90.71%, then 90.80% and 1.43%. The short messages preserve
mostly separate halves under these replacements.

Hybrid's file held 196,608 bytes for all 512 records plus
27,087,205 for one model, totaling 27,283,813. Two used 262,144
plus 27,087,049, totaling 27,349,193. Both exclude the shared
tokenizer. Huffman used 149,015 bytes including its codebook.

| Validation update | Hybrid | Two |
|---:|---:|---:|
| 0 | 5.23% | 11.69% |
| 500 | 58.79% | 74.22% |
| 2,000 | 66.93% | 79.23% |
| 5,000 | 72.73% | 82.93% |
| 10,000 | 76.70% | 84.91% |
| 20,000 | 79.69% | 87.84% |
| 30,000 | 81.24% | 90.12% |

Each validation used the training precision on 64 separate
passages. Both fits completed, in 659 and 717 seconds with other
work overlapping. No speed comparison.

## Checks and reproduction

Preflight reproduced the F324 Random 64-ID FP16 packets and choices,
F280 Hybrid on the F357 panel and [F270 Two](../00270-subword-binary/README.md)
on its original panel. All 512 passages were distinct, with 85,317
top-100 positions, 45,755 others and 3,930 distinct IDs. Independent
packing and inverse, source erasure, rotated donors, training forward,
surrogate and end-to-end gradients, optimizer reset and zero and
positive updates passed. The first setup attempt sent uint16
subwords directly to an embedding during a diagnostic. Converting
the diagnostic IDs to the same long integer type as training and
repeating the entire qualification resolved this before fitting.

Fresh replay matched terminal validation, packet bytes and choices.
Independent cost error was below 8e−15. Five study tests, both
repository suites and CPU recovery of the draws, weights' digests,
packet files, scores, intervals and decisions passed. The closed
exam stayed sealed.

Use the [Makefile](Makefile) with the archived F257, F266, F270,
F280, F324 and F357 inputs on the 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
# Inspect setup.json against the registered gates before any authorized fit.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
