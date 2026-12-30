# F233 · Which layer loses the distant name?

**Success on the layer test** · [Design](../tasks/00221-fold-depth.md)
· [Code](../dev/fold_depth.py) · [Tests](../dev/test_fold_depth.py)
· [Independent audit](../dev/audit233.py) · Source `a893de5d` · `exp/00233`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00233/001_depth/verified.json)

**Restoring full attention only in layer four recovered 92% and
87% of the net far-name deficit.** Restoring the first three
layers together recovered just 6% and 17%. Ordinary text loss
behaved differently. The early layers closed almost the entire
gap in bits per byte. Full attention in layer four alone made
that loss slightly worse on both starts.

For a limited number of extra reads, try reopening specific
pages in the final layer. Preserve separate tests for ordinary
text and distant details. Better average next-byte probabilities
gave little assurance about these name choices.

## The same reader, seven settings

Use both frozen [F157](../00157-story-normalized-long/README.md)
Dense models on the [F228](../00228-fold-scatter/README.md)
paired stories and 32 [F223](../00223-fold-front/README.md)
ordinary TinyStories report passages. All inputs have 8,192
positions. No reader gets the name locations.

Each letter denotes one layer in order. **D** restores full
causal attention. **F** uses Fold128, keeping the causal part of
the current 128-byte block, one previous block in layers 1–3,
four in layer 4, and 128 count-weighted means for each older
age band. All settings reuse the same projections, positions,
normalization, residual paths and weights for a given start.
Every setting with a D has quadratic work.

Slots count millions of legal attention scores per head summed
over the layers. The final-layer intervention uses slightly
fewer than any earlier single-layer intervention because layer
four already had a wider window. These counts exclude padding,
packing and group computation. They give no timing guarantee.

Medium and far each have 128 stories. A win requires preferring
the matching second name for **both** versions of the first
spelling. Score entire candidates by the sum of their next-byte
log probabilities. Ordinary loss changes are in bits per byte,
lower is better. Brackets give 95% percentile intervals from
5,000 paired passage draws.

| Start | Policy | Slots M | Bits/byte | Δ Dense | Δ FFFF [95%] | Medium | Far | Net rescue |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1461 | DDDD | 134.23 | 0.75948 | +0.00000 | -0.02112 [-0.02236, -0.02000] | 122 | 109 | 100.0% |
| 1461 | FFFF | 29.59 | 0.78060 | +0.02112 | +0.00000 [+0.00000, +0.00000] | 122 | 59 | 0.0% |
| 1461 | FFFD | 53.72 | 0.78208 | +0.02260 | +0.00148 [+0.00086, +0.00212] | 120 | 105 | 92.0% |
| 1461 | DDDF | 110.10 | 0.76090 | +0.00141 | -0.01971 [-0.02080, -0.01865] | 123 | 62 | 6.0% |
| 1461 | DFFF | 56.43 | 0.77383 | +0.01434 | -0.00678 [-0.00762, -0.00595] | 122 | 61 | 4.0% |
| 1461 | FDFF | 56.43 | 0.76973 | +0.01025 | -0.01087 [-0.01166, -0.01007] | 122 | 62 | 6.0% |
| 1461 | FFDF | 56.43 | 0.77425 | +0.01477 | -0.00635 [-0.00709, -0.00562] | 121 | 62 | 6.0% |
| 1462 | DDDD | 134.23 | 0.74983 | +0.00000 | -0.02744 [-0.02899, -0.02587] | 124 | 114 | 100.0% |
| 1462 | FFFF | 29.59 | 0.77727 | +0.02744 | +0.00000 [+0.00000, +0.00000] | 122 | 68 | 0.0% |
| 1462 | FFFD | 53.72 | 0.77897 | +0.02914 | +0.00170 [+0.00109, +0.00235] | 120 | 108 | 87.0% |
| 1462 | DDDF | 110.10 | 0.75108 | +0.00124 | -0.02619 [-0.02755, -0.02481] | 126 | 76 | 17.4% |
| 1462 | DFFF | 56.43 | 0.76973 | +0.01989 | -0.00754 [-0.00807, -0.00701] | 124 | 67 | -2.2% |
| 1462 | FDFF | 56.43 | 0.76094 | +0.01110 | -0.01633 [-0.01733, -0.01534] | 125 | 72 | 8.7% |
| 1462 | FFDF | 56.43 | 0.76834 | +0.01851 | -0.00893 [-0.01001, -0.00785] | 124 | 72 | 8.7% |

Net rescue divides the change in far wins from FFFF by the gap
between DDDD and FFFF. FFFD gained 46 of 50 and 40 of 46 on
net, clearing the required 40 and 37. It lost two net medium
pairs on both starts, within the six allowed. DDDF missed
80% recovery on both. No early layer alone gained more than
four net far pairs. Restoring layer two alone gave the biggest
ordinary loss improvement among the single-layer settings.

## Which pairs returned?

The +/− columns give newly won and lost stories against FFFF.
Original recovered counts wins that DDDD had and FFFF lost.
A setting can also gain stories both controls missed. FFFD
recovered 44 and 40 of those original lost pairs. The change
in win rate is in percentage points. Intervals here and for
costs below use 5,000 paired whole-story draws within page.

| Start | Policy | Medium +/− | Δ pp [95%] | Far +/− | Δ pp [95%] | Original recovered |
|---|---|---:|---:|---:|---:|---:|
| 1461 | DDDD | 1/1 | +0.00 [-1.56, +1.56] | 50/0 | +39.06 [+31.25, +46.88] | 50/50 |
| 1461 | FFFD | 1/3 | -1.56 [-4.69, +0.78] | 47/1 | +35.94 [+28.12, +43.75] | 44/50 |
| 1461 | DDDF | 1/0 | +0.78 [+0.00, +2.34] | 4/1 | +2.34 [-0.78, +5.47] | 4/50 |
| 1461 | DFFF | 0/0 | +0.00 [+0.00, +0.00] | 3/1 | +1.56 [-0.78, +3.91] | 2/50 |
| 1461 | FDFF | 0/0 | +0.00 [+0.00, +0.00] | 4/1 | +2.34 [-0.78, +5.47] | 4/50 |
| 1461 | FFDF | 1/2 | -0.78 [-3.12, +1.56] | 3/0 | +2.34 [+0.00, +4.69] | 2/50 |
| 1462 | DDDD | 4/2 | +1.56 [-1.56, +4.69] | 46/0 | +35.94 [+28.12, +42.97] | 46/46 |
| 1462 | FFFD | 0/2 | -1.56 [-3.91, +0.00] | 41/1 | +31.25 [+23.44, +39.06] | 40/46 |
| 1462 | DDDF | 4/0 | +3.12 [+0.78, +6.25] | 9/1 | +6.25 [+2.34, +10.16] | 9/46 |
| 1462 | DFFF | 2/0 | +1.56 [+0.00, +3.12] | 2/3 | -0.78 [-3.91, +2.34] | 2/46 |
| 1462 | FDFF | 3/0 | +2.34 [+0.00, +4.69] | 6/2 | +3.12 [-0.78, +7.03] | 5/46 |
| 1462 | FFDF | 2/0 | +1.56 [+0.00, +3.91] | 7/3 | +3.12 [-0.78, +7.81] | 6/46 |

## Position of the first spelling

At the query before the answer, all 128 medium first spellings
fit within layer four's four full previous blocks. The nearest
older 128-byte band gets one entry per byte. Of the 128 far
spellings, 29 end inside that band, including 28 completely
inside it and one crossing the edge. The other 99 end earlier.
The final three columns group the same far stories by number
of intervening bytes.

| Start | Policy | Singleton /29 | Older /99 | 640–767 /56 | 768–1,023 /52 | 1,024+ /20 |
|---|---|---:|---:|---:|---:|---:|
| 1461 | DDDD | 27 | 82 | 48 | 46 | 15 |
| 1461 | FFFF | 27 | 32 | 36 | 21 | 2 |
| 1461 | FFFD | 26 | 79 | 45 | 45 | 15 |
| 1461 | DDDF | 27 | 35 | 36 | 23 | 3 |
| 1461 | DFFF | 28 | 33 | 38 | 21 | 2 |
| 1461 | FDFF | 27 | 35 | 36 | 23 | 3 |
| 1461 | FFDF | 28 | 34 | 37 | 22 | 3 |
| 1462 | DDDD | 28 | 86 | 52 | 45 | 17 |
| 1462 | FFFF | 26 | 42 | 39 | 27 | 2 |
| 1462 | FFFD | 27 | 81 | 50 | 42 | 16 |
| 1462 | DDDF | 28 | 48 | 41 | 32 | 3 |
| 1462 | DFFF | 25 | 42 | 37 | 28 | 2 |
| 1462 | FDFF | 27 | 45 | 40 | 30 | 2 |
| 1462 | FFDF | 25 | 47 | 40 | 30 | 2 |

On the 99 older names FFFD rose from 32 to 79 and from 42 to
81 wins. In the longest group it rose from 2 to 15 and 2 to
16 out of 20. These are descriptive groups. Distance, content
and alignment can all vary together. An exact last layer sees
the representations produced by the first three layers. This
test does not isolate a specific attention head, key or value.

## Answer costs

Effect is the median half shift in log odds when the first
spelling changes. Costs give mean bits for matching / swapped
whole candidates. Δ matching compares to FFFF. Full attention
in layer four reduced matching far-name cost by 2.52 and
2.67 bits even while ordinary text loss rose.

| Start | Policy | Medium effect | Costs | Δ matching [95%] | Far effect | Costs | Δ matching [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | DDDD | 11.30 | 2.85/13.77 | -0.08 [-0.17, +0.01] | 7.45 | 4.67/12.51 | -2.46 [-2.79, -2.14] |
| 1461 | FFFF | 11.40 | 2.93/14.18 | +0.00 [+0.00, +0.00] | 4.08 | 7.13/11.67 | +0.00 [+0.00, +0.00] |
| 1461 | FFFD | 10.61 | 3.00/13.46 | +0.06 [+0.02, +0.10] | 7.21 | 4.61/12.04 | -2.52 [-2.83, -2.21] |
| 1461 | DDDF | 11.89 | 2.82/14.43 | -0.12 [-0.20, -0.02] | 4.46 | 7.23/12.05 | +0.10 [-0.01, +0.21] |
| 1461 | DFFF | 11.96 | 2.90/14.42 | -0.03 [-0.08, +0.02] | 3.95 | 7.32/11.86 | +0.19 [+0.10, +0.27] |
| 1461 | FDFF | 11.90 | 2.88/14.65 | -0.05 [-0.11, +0.00] | 4.51 | 7.12/11.97 | -0.01 [-0.10, +0.09] |
| 1461 | FFDF | 11.28 | 2.91/13.79 | -0.02 [-0.07, +0.03] | 4.09 | 7.14/11.63 | +0.01 [-0.08, +0.10] |
| 1462 | DDDD | 10.97 | 2.58/13.76 | -0.36 [-0.48, -0.24] | 8.78 | 4.11/12.58 | -2.94 [-3.29, -2.60] |
| 1462 | FFFF | 11.50 | 2.93/14.53 | +0.00 [+0.00, +0.00] | 4.18 | 7.05/11.87 | +0.00 [+0.00, +0.00] |
| 1462 | FFFD | 10.56 | 2.96/13.93 | +0.03 [-0.02, +0.07] | 8.15 | 4.38/12.48 | -2.67 [-3.01, -2.34] |
| 1462 | DDDF | 11.69 | 2.57/14.28 | -0.36 [-0.48, -0.25] | 4.94 | 6.66/11.80 | -0.39 [-0.54, -0.25] |
| 1462 | DFFF | 10.97 | 2.85/14.29 | -0.09 [-0.17, -0.01] | 4.44 | 6.98/11.60 | -0.08 [-0.15, +0.00] |
| 1462 | FDFF | 11.67 | 2.82/14.63 | -0.12 [-0.18, -0.06] | 4.77 | 7.14/12.13 | +0.09 [-0.02, +0.20] |
| 1462 | FFDF | 12.10 | 2.78/14.46 | -0.16 [-0.24, -0.08] | 4.60 | 6.79/11.88 | -0.26 [-0.38, -0.14] |

## Checks and reproduction

Rebuilt all 1,056 prompt variants including eight pilots. The
four controls reproduced all 4,096 F228 candidate scores exactly.
The largest discrepancy across 128 ordinary F223 passage costs
was 7.60e−7 bits per byte. Traced the attention functions through
all 56 layer choices. On every policy and start, changing future
bytes preserved earlier logits exactly and changed visible ones.
The independent pilot reductions agreed within 1.40e−13 bits.

A fresh process replayed all seven policies on both starts.
Independent reductions agreed within 1e−6 bits per candidate
and 1e−7 bits per byte per ordinary passage. A separate CPU
audit recounted the comparisons, memberships, legal slots,
intervals and decision. Four focused CPU tests passed.
Open development examples only. No training. Closed exam sealed.

Use the archived F157, F223 and F228 evidence with the same
TinyStories cache and source shard data24 on an RTX 3090.
Run from this directory.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight
```

After admission, use the same inputs and output folder.

```sh
make run verify
```

The ten-minute GPU limit covers all three phases. After setup
finished in 96 seconds we moved 30 seconds of the unused setup
allowance to replay, setting the limits to 105, 205 and 290
seconds respectively. No examples, controls or criteria changed.
