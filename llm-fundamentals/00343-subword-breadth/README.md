# F343 · Spend 1,024 bytes on a wide or a precise tree?

**Complete · Both comparisons passed**
· [Plan](../tasks/00331-subword-breadth.md)
· [Measurement](../dev/subword_fixedbytes.py)
· [Tests](../dev/test_subword_fixedbytes.py)
· [Audit](../dev/audit343.py)
· Source `f77c35cd` · `exp/00343`
· [Results](/home/user/data/research/llm-fundamentals/exp_00343/001_breadth/verified.json)

**Two 128-subword messages at eight bits recovered 91.68% of the
text, up from 68.97% for one FP16 root at the same byte cost.**
Every one of the 512 passages improved. The reader handles four
vector slots instead of two. **No whole passage survived intact**
in any of the 28 settings.

## The same 1,024 bytes per 256 subwords

Freeze both [F324](../00324-subword-deepcopy/README.md) writers and
readers. Plain continued on clean text. Random continued replacing
one eighth of the text with arbitrary IDs and copying the result.
Save one level of the original tree. Apply [F266](../00266-subword-precision/README.md)
scalar packing to those messages only, with no extra scale per
message. Read each independently. Every generated child still
crosses its edge at FP16. Each vector has 256 components and each
message two vectors.

| Messages × IDs | Bits per component | Slots | Plain correct | Random correct | Plain exact spans | Random exact spans |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 256 | 16 | 2 | 68.97% | 64.45% | 0/512 | 0/512 |
| 2 × 128 | 8 | 4 | **91.68%** | **90.18%** | 2/1,024 | 0/1,024 |
| 4 × 64 | 4 | 8 | 81.89% | 71.75% | 1/2,048 | 0/2,048 |
| 8 × 32 | 2 | 16 | 30.34% | 21.09% | 0/4,096 | 0/4,096 |
| 16 × 16 | 1 | 32 | 12.89% | 9.04% | 0/8,192 | 0/8,192 |

The designated Plain comparison gained **22.71 percentage points**
[22.42, 23.00]. It fixed 30,118 of the single root’s wrong IDs
and broke 351. It retained all but 0.16 points of the original
two-message FP16 read. The target was 90%, a gain of ten points,
a positive lower bound, 30 points over unrelated messages and
no more than five points lost to rounding. Random gained 25.73
points [25.43, 26.04] in the corresponding descriptive comparison.

### What happened to unusual words?

Plain scored the following over 85,317 appearances of the top
100 training IDs and 45,755 other positions. The equal-type check
takes just the first occurrence of each of 3,930 distinct report
IDs. An unrelated donor comes from half a panel away.

| IDs per message | Top 100 | Other | One vote per ID | Bits per predicted ID | Donor |
|---:|---:|---:|---:|---:|---:|
| 256 | 84.38% | 40.23% | 571 | 2.170 | 1.61% |
| 128 | 98.86% | 78.28% | 1,613 | 0.664 | 1.49% |
| 64 | 86.44% | 73.41% | 2,051 | 1.197 | 1.42% |
| 32 | 34.86% | 21.92% | 586 | 7.075 | 0.99% |
| 16 | 15.54% | 7.96% | 214 | 10.418 | 0.81% |

The eight-bit pair led on running text. Four 64s at four bits
recalled more distinct IDs in the equal-type check. Random showed
the same reversal, with 1,474 against 2,033. At full precision
four Random messages had restored 351 entire passages. Their
four-bit versions lost every intact passage. All 512 sets of bytes
were distinct even at one bit.

## Double the length by grouping

The primary pass triggered the registered extension. Keep each
starting offset and include the next 256 contiguous IDs. Each
512-ID passage now consists of **independently decoded groups**.
There is no sixth merge or interaction across groups. Half of
these positions overlap the first test.

| Total bytes | Messages × IDs | Bits per component | Plain correct | Random correct |
|---:|---|---:|---:|---:|
| 2,048 | 2 × 256 | 16 | 68.88% | 64.41% |
| 2,048 | 4 × 128 | 8 | **91.54%** | **90.08%** |
| 2,048 | 8 × 64 | 4 | 81.80% | 71.71% |
| 2,048 | 16 × 32 | 2 | 30.44% | 20.99% |
| 2,048 | 32 × 16 | 1 | 12.81% | 9.16% |
| 1,024 | 2 × 256 | 8 | **68.55%** | **63.87%** |
| 1,024 | 4 × 128 | 4 | 59.39% | 49.33% |
| 1,024 | 8 × 64 | 2 | 16.90% | 12.06% |
| 1,024 | 16 × 32 | 1 | 6.14% | 5.62% |

At 2,048 bytes the designated Plain gain was 22.66 points
[22.45, 22.87], again positive on all 512 passages. Donors got
1.42%. At the original 1,024 bytes the best setting lost about
23 points relative to the best doubled budget. All intervals
resample 512 complete passages 5,000 times. They describe variation
across this open text panel, with one pair of frozen trees.

Eight bits is a useful starting point for these saved messages.
Increasing the slot count also changes the work to process them.
For exact storage, packed IDs already take 448 and 896 bytes at
these lengths. If the goal is a smaller latent archive, test
training through the four-bit bottleneck next, with an equal-byte
eight-bit baseline and an equal-type vocabulary check.

## Reproduce

Use the [Makefile](Makefile), F257, F266 and F324 on the RTX 4090.
The closed exam remained sealed. The first preflight changed
65 of 4,096 original choices when doubling the GPU batch for
512-ID passages. Keeping 2,048 subwords per batch restored exact
choices. All FP16 reference packets and predictions reproduced.
The paired 512-ID measurements also preserved the first half’s
bytes and choices at every matched precision.

The first measurement stopped after four rows because the new
Python module names overlapped F310. The corrected source restored
both F310 files against their archived hashes and passed F310’s
five tests. The replacement campaign requalified the unchanged
plan under distinct filenames. All four partial rows reproduced
exactly. Only the complete run enters the comparisons.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [requirements](../tasks/00331-subword-breadth.json).
The independent packer, inverse, donor rotation, source erasure,
both panel alignments and all byte budgets passed.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Six tests, the initial shared suite, fresh model and packet replay,
and independent CPU recount passed. Maximum difference between the
two bits reductions was 1.43 × 10⁻¹⁴.
