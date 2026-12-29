# F163 · Do four early positions protect ordinary language prediction?

**Negative · 29 December 2026** · [Plan](../tasks/00151-prefix-keys.md) · [Setup](/home/user/data/research/llm-fundamentals/exp_00163/001_prefix/setup.json) · [Independent checks](/home/user/data/research/llm-fundamentals/exp_00163/001_prefix/verified.json)

**Guaranteeing the first four bytes failed to repair ordinary
prediction.** Prefix cost 0.41234 and 1.21955 bits per byte versus
the full reader. Relative to the identical budget without any
reservations, savings were 0.00016 and 0.00538. Reserving four
other positions in the same block did about as well.

The separate name selection test passed. With the four early
slots held constant, prioritizing capitals beat random priority
by 65.6 and 62.5 percentage points at gaps of 256–511 bytes.

## Four bytes within the same 16 slots

Start with the two frozen, normalized Dense readers and reproduce
[F162](../00162-name-landmarks/README.md) on the same 3090.
Full reads all causal positions. Local reads only the previous
128-byte block and the causal portion of the current block.
Random adds 16 exact positions per older range, with one priority
permutation. Capitals prioritizes uppercase ASCII letters and the
next three bytes. Neither receives the name pair or query location.

Three additional masks guarantee four positions. Where the first
block has left the local window, these positions take priority over
every other key in their range. They displace lower priorities as
needed. No range grows. Before then, local visibility stays causal.

* Prefix keeps bytes 0–3 and otherwise uses Capitals.
* Middle keeps bytes 64–67 and otherwise uses Capitals.
* PrefixRandom keeps bytes 0–3 and otherwise uses Random.

This tests an idea from [Xiao et al.](https://arxiv.org/abs/2309.17453)
in a different setting. Their streaming design retained initial
positions alongside recent ones. Here we modify which earlier
bytes a frozen model can see inside a 2,048-byte window.

## Ordinary prediction and name retrieval

Loss is FP64 bits per byte on all 524,288 open validation targets.
Cost is the difference from Full. Forward times are descriptive
medians for 32 synchronized FP32 batches of 8 × 2,048 after four
warmup batches. Last four columns count stories where both versions
of the name were preferred in their own context out of 128 per gap.
All groups use the paired [F158 stories](../00158-normalized-name/README.md).

| Start / mask | Bits/byte | Cost | Accuracy | Forward ms | 0–127 | 128–255 | 256–511 | 640+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1461 / Full | 0.70390 | +0.00000 | 84.34% | 17.77 | 128 | 123 | 107 | 52 |
| 1461 / Local | 1.23065 | +0.52675 | 74.97% | 12.14 | 128 | 104 | 0 | 0 |
| 1461 / Random | 1.12549 | +0.42159 | 76.89% | 13.27 | 128 | 104 | 1 | 2 |
| 1461 / Capitals | 1.11640 | +0.41250 | 77.07% | 13.39 | 128 | 120 | 106 | 68 |
| 1461 / Prefix | 1.11624 | +0.41234 | 77.08% | 13.46 | 128 | 120 | 106 | 71 |
| 1461 / Middle | 1.11701 | +0.41311 | 77.06% | 13.49 | 128 | 120 | 98 | 61 |
| 1461 / PrefixRandom | 1.12520 | +0.42129 | 76.90% | 13.42 | 128 | 104 | 22 | 34 |
| 1462 / Full | 0.69878 | +0.00000 | 84.43% | 18.21 | 127 | 123 | 116 | 63 |
| 1462 / Local | 1.58878 | +0.89000 | 67.79% | 12.29 | 127 | 103 | 0 | 0 |
| 1462 / Random | 1.71126 | +1.01248 | 65.42% | 13.45 | 127 | 103 | 9 | 2 |
| 1462 / Capitals | 1.92370 | +1.22492 | 61.34% | 13.52 | 127 | 120 | 112 | 42 |
| 1462 / Prefix | 1.91832 | +1.21955 | 61.44% | 13.52 | 127 | 120 | 111 | 44 |
| 1462 / Middle | 1.91746 | +1.21869 | 61.46% | 13.48 | 127 | 120 | 107 | 28 |
| 1462 / PrefixRandom | 1.71119 | +1.01241 | 65.42% | 13.38 | 127 | 103 | 31 | 34 |

### Did the beginning of the row matter?

Positive values favor Prefix. Use 5,000 paired draws over 64 blocks
of 8,192 validation bytes with seed 163. Require Prefix within 0.05
bits per byte of Full, retaining 75% of the Full primary name count.
Require at least 0.05 less loss than Capitals and Middle and positive
lower confidence limits against both on each start.

| Start | Reference | Reference minus Prefix |
|---|---:|---:|
| 1461 | Full | -0.41234 [-0.41714, -0.40748] |
| 1461 | Capitals | +0.00016 [-0.00004, +0.00036] |
| 1461 | Middle | +0.00077 [+0.00060, +0.00093] |
| 1461 | PrefixRandom | +0.00895 [+0.00720, +0.01059] |
| 1462 | Full | -1.21955 [-1.23981, -1.19890] |
| 1462 | Capitals | +0.00538 [+0.00386, +0.00692] |
| 1462 | Middle | -0.00086 [-0.00151, -0.00016] |
| 1462 | PrefixRandom | -0.20713 [-0.22444, -0.19114] |

### Does the rest of the selection still matter?

Compare Prefix to PrefixRandom on the same paired names. Require
a ten-point advantage and a positive lower bound for 256–511 bytes
on each start. Resample 128 stories within the gap 5,000 times
with seed 162. The 640+ result is descriptive.

| Start | Share of Full at 256–511 | 256–511 gain in points | 640+ gain in points |
|---|---:|---:|---:|
| 1461 | 99.1% | +65.62500 [+56.25000, +74.21875] | +28.90625 [+18.75000, +39.06250] |
| 1462 | 95.7% | +62.50000 [+53.90625, +70.31250] | +7.81250 [-1.56250, +17.96875] |

### Did the earlier name overlap the reserved bytes?

This exploratory split was added after inspecting the open stories.
Every overlapping name started at byte zero and fit entirely in bytes 0–3.
Both Prefix and PrefixRandom therefore kept the complete name in those cases.
Cells count stories with both variants correct. Parentheses give the group size.
The registered comparison uses all 128 stories per gap.

| Gap | Seed | Earlier name | Full | Capitals | Prefix | PrefixRandom |
|---|---:|---|---:|---:|---:|---:|
| 256–511 | 1461 | At zero (32) | 14 | 19 | 19 | 21 |
| 256–511 | 1461 | Later (96) | 93 | 87 | 87 | 1 |
| 256–511 | 1462 | At zero (32) | 23 | 24 | 24 | 23 |
| 256–511 | 1462 | Later (96) | 93 | 88 | 87 | 8 |
| 640+ | 1461 | At zero (63) | 9 | 25 | 28 | 32 |
| 640+ | 1461 | Later (65) | 43 | 43 | 43 | 2 |
| 640+ | 1462 | At zero (63) | 20 | 18 | 20 | 32 |
| 640+ | 1462 | Later (65) | 43 | 24 | 24 | 2 |

**At 640+ the entire gain from Prefix over Capitals occurred in
the cases that already had the name in the reserved positions.**
When the first name appeared later, those two masks had identical
counts on both starts. At 256–511 the large advantage of capitals
over random positions survived removing the overlap. This split
also shows a weakness in the original long-gap control. Full
scored 43/65 twice on later names but only 9 and 20 out of 63
on names at byte zero. Position, context before the name and
story content are confounded. Test them separately before
attributing the difference to the first byte itself.
[Read back the split](../dev/prefix_overlap.py).

## Verification and limits

The first setup attempt recorded 14 pilot measurements with the
old study's count of eight. Admission stopped before scoring. We
[kept the failure](/home/user/data/research/llm-fundamentals/exp_00163/first-attempt.log),
corrected the count to derive it from the complete grid and repeated
setup. The criteria were unchanged.

All 14 checks on 32 pilot pairs were perfect. The largest absolute
logit discrepancy against explicit FP64 computation was below
1.53 × 10⁻¹³. Suffix perturbations gave zero change. The repeated
masks reproduced F162. All validation targets were also scored by
direct FP64 log-sum-exp. Aggregate loss changed by less than
1.66 × 10⁻⁸ bits per byte. The successful setup, measurement and
check took 151.81 seconds.

This exercise reuses open examples and a spelling clue specific to
the task. Rank reservations only test sensitivity to the selected
positions. Inferring an attention sink would require further
interventions on keys, values and actual attention probabilities.
The closed exam stayed sealed.

Use the topic environment, the F146 cache and verified F156, F158
and F162 outputs. Review the setup before running the comparison.

```sh
export OUT=/tmp/rebuild-f163/001_prefix CUDA_VISIBLE_DEVICES=0
make -C ../dev test_all
make test preflight
make run verify
make -C ../dev test_all
```

[Reserved positions and verification](../dev/prefix_keys.py) · [Underlying selector](../dev/landmarks.py) · [Tests](../dev/test_prefix_keys.py)
