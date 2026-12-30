# F227 · Can age bands retain names late in a long prompt?

**Negative for Fold128** · [Plan](../tasks/00215-fold-placement.md)
· [Reader](../dev/fold_placement.py) · [Tests](../dev/test_fold_placement.py)
· [Recount](../dev/audit227.py) · Code `2c4061fd` · `exp/00227`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00227/001_place/verified.json)

**Fold128 got 122 / 118 medium pairs and 83 / 78
far pairs.** Dense got 120 / 119 and 106 / 103.
All three compressed readers passed the medium check and missed
the far check. Fold128 fell short by two and five pairs. At the
smaller budget, moving detail toward the exact window gained
22 and 31 far pairs over splitting it evenly.

## One placement change

Keep the [F223](../00223-fold-front/README.md) frozen F157 Dense models,
starts 1461 / 1462, and the same 128 paired stories per gap. Reuse
[F217](../00217-prompt-shift/README.md) exactly. Add 6,144 ordinary bytes
to each story using report rows 512–767 in order, ending with two
newlines. Use the same prefix for all four combinations of first and
second name in one story. Both mentions shift by 48 full blocks.
Their gap and positions within blocks stay fixed. The shift changes
absolute position and adds actual content, including other names.

Dense reads the whole prefix. The other three policies see the current
causal 128-byte block and one preceding block in layers 1–3, four in
layer 4. Each earlier band spans one, two, four or successively more
blocks going back in time. Fold64 and Fold128 retain 64 and 128 means
per band respectively, each weighted by the actual number of keys.
Front64 redistributes Fold64's slots toward the nearest band. All four
run without a request cue, supplying the model only the text. There is
no training. See [F223's allocation](../00223-fold-front/README.md#identical-numbers-of-attention-entries).

## Following the earlier name

Score every candidate by summing its byte log probabilities from
the preceding logits. Require the correct complete spelling to win
strictly under both versions of the first mention. Early scores use
the original 2,048-byte inputs. Late scores use 8,192-byte inputs.
Each late score must reach 80% of Dense on the **same** start and
gap. Medium has 256–511 intervening bytes. Far has 640 or more.
The thresholds are 96 / 96 medium and 85 / 83 far. Fold128 needs
both gaps on both starts. Correct bits average the negative log₂
probability of the correct full name across both versions.

| Gap | Reader | Early /128 | Late /128 | Correct bits late | Decision |
|---|---|---|---|---|---|
| medium | Dense | 95 / 98 | 120 / 119 | 2.63 / 2.53 | control |
| medium | Fold64 | 94 / 99 | 123 / 116 | 2.71 / 2.99 | pass |
| medium | Front64 | 94 / 99 | 123 / 118 | 2.60 / 2.72 | pass |
| medium | Fold128 | 95 / 98 | 122 / 118 | 2.61 / 2.71 | pass |
| far | Dense | 33 / 41 | 106 / 103 | 4.81 / 4.68 | control |
| far | Fold64 | 10 / 18 | 49 / 37 | 8.67 / 8.77 | miss |
| far | Front64 | 10 / 17 | 71 / 68 | 7.42 / 7.28 | miss |
| far | Fold128 | 30 / 38 | 83 / 78 | 6.56 / 6.52 | miss |

The far gap between Dense and Fold128 grew from three pairs on
each early start to 23 and 25 after adding the prefix. All readers
actually improved in absolute counts. Dense improved more. Fold128
reached 78.3% and 75.7% of the late Dense counts. Some wins differed
between the two readers. Fold128 won eight and seven far pairs that
Dense missed, while losing 31 and 32 Dense had solved. The correct
far name cost 1.75 and 1.84 extra bits on average.

Front64 and Fold64 differed by at most one far pair on early prompts.
Their larger difference on late prompts shows how much the result of
an equal-cost comparison can depend on the input layout. This test
changes both position and content, so it cannot separate those causes.
At the late targets both Front64 and Fold128 give the nearest band
outside the exact window one slot per byte. A useful follow-up would
check recall when the earlier name is entirely beyond that band in
every layer.

## What changed on the same stories?

Won and lost count pairs gained and dropped against a reference.
The difference in percentage points uses 5,000 paired whole-story
resamples shared across policies. Intervals are descriptive.
The Early reference is the same reader before the shift.
The Dense reference uses **late** inputs.

| Seed | Gap | Reader | Won / lost vs Early | Change [95%] | Won / lost vs Dense | Change [95%] |
|---|---|---|---|---|---|---|
| 1461 | medium | Dense | 27 / 2 | +19.53 [+12.50, +27.34] | — | — |
| 1461 | medium | Fold64 | 29 / 0 | +22.66 [+15.62, +30.47] | 4 / 1 | +2.34 [-0.78, +6.25] |
| 1461 | medium | Front64 | 30 / 1 | +22.66 [+15.62, +30.47] | 3 / 0 | +2.34 [+0.00, +5.47] |
| 1461 | medium | Fold128 | 27 / 0 | +21.09 [+14.06, +28.12] | 3 / 1 | +1.56 [-1.56, +4.69] |
| 1461 | far | Dense | 74 / 1 | +57.03 [+47.66, +65.62] | — | — |
| 1461 | far | Fold64 | 40 / 1 | +30.47 [+22.66, +39.06] | 1 / 58 | -44.53 [-53.12, -35.16] |
| 1461 | far | Front64 | 61 / 0 | +47.66 [+39.06, +56.25] | 7 / 42 | -27.34 [-36.72, -17.97] |
| 1461 | far | Fold128 | 60 / 7 | +41.41 [+31.25, +51.56] | 8 / 31 | -17.97 [-27.34, -9.38] |
| 1462 | medium | Dense | 24 / 3 | +16.41 [+9.36, +23.44] | — | — |
| 1462 | medium | Fold64 | 21 / 4 | +13.28 [+6.25, +21.09] | 3 / 6 | -2.34 [-7.03, +2.34] |
| 1462 | medium | Front64 | 21 / 2 | +14.84 [+7.81, +21.88] | 3 / 4 | -0.78 [-4.69, +3.12] |
| 1462 | medium | Fold128 | 22 / 2 | +15.62 [+8.59, +22.66] | 3 / 4 | -0.78 [-4.69, +3.12] |
| 1462 | far | Dense | 67 / 5 | +48.44 [+38.28, +58.59] | — | — |
| 1462 | far | Fold64 | 27 / 8 | +14.84 [+6.25, +23.44] | 1 / 67 | -51.56 [-60.16, -42.19] |
| 1462 | far | Front64 | 52 / 1 | +39.84 [+31.25, +48.44] | 7 / 42 | -27.34 [-36.72, -17.19] |
| 1462 | far | Fold128 | 47 / 7 | +31.25 [+21.09, +40.62] | 7 / 32 | -19.53 [-28.12, -10.94] |

A prefix sometimes contains one or both candidates as whole words.
These rows split the **late** counts accordingly. Name frequencies
and stories vary between groups, so this split cannot isolate the
effect of a distractor.

| Gap | Matching candidate in prefix | Pairs | Dense | Fold64 | Front64 | Fold128 |
|---|---|---:|---|---|---|---|
| medium | yes | 94 | 87 / 86 | 91 / 87 | 90 / 88 | 90 / 88 |
| medium | no | 34 | 33 / 33 | 32 / 29 | 33 / 30 | 32 / 30 |
| far | yes | 78 | 64 / 60 | 29 / 25 | 43 / 45 | 52 / 52 |
| far | no | 50 | 42 / 43 | 20 / 12 | 28 / 23 | 31 / 26 |

## Full prompt timing

One RTX 4090 in FP32. Use F223's 32 ordinary 8,192-byte passages
(rows 256–287) in 16 resident batches of two. Clear the layout cache
and warm one batch for each reader in each order. Include all
four layers, averages, packing and logits. Exclude setup, scoring
and I/O. Measure synchronous wall time. Start with the four readers
in table order, reverse, rotate the original by two and reverse
the rotation. Divide Dense seconds by reader seconds within each
order and take the median. The memory column is the maximum peak
allocated across orders, including resident layouts. The 1.25×
timing floor is separate from the primary decision.

| Seed | Reader | Four ratios | Median | Median seconds | Peak MiB |
|---|---|---|---:|---:|---:|
| 1461 | Dense | 1.000, 1.000, 1.000, 1.000 | 1.000× | 0.3154 | 262.4 |
| 1461 | Fold64 | 1.721, 1.724, 1.733, 1.726 | 1.725× | 0.1826 | 572.1 |
| 1461 | Front64 | 1.718, 1.718, 1.725, 1.726 | 1.722× | 0.1830 | 572.1 |
| 1461 | Fold128 | 1.253, 1.257, 1.260, 1.258 | 1.258× | 0.2508 | 773.4 |
| 1462 | Dense | 1.000, 1.000, 1.000, 1.000 | 1.000× | 0.3153 | 262.4 |
| 1462 | Fold64 | 1.725, 1.727, 1.719, 1.724 | 1.724× | 0.1829 | 572.1 |
| 1462 | Front64 | 1.723, 1.720, 1.717, 1.718 | 1.719× | 0.1834 | 572.1 |
| 1462 | Fold128 | 1.260, 1.258, 1.254, 1.255 | 1.256× | 0.2510 | 773.4 |

Counting the padded attention rectangles gives 268,435,456 entries for
Dense, 23,576,576 for either 64-slot policy and 35,618,816 for
Fold128 per head across four layers. This counts positions in
the computation, independent of whether the backend materializes
each score. The three compressed readers use
O(n log n) attention and group construction at fixed width.
These prompt timings cannot establish training speed or latency
for generating one token at a time.

All three compressed readers cleared the 1.25× timing floor.
Fold128 barely cleared it on this machine and used 2.95 times
Dense's peak allocated memory. The two smaller policies reached
roughly 1.72× and used 2.18 times Dense's peak. Fewer attention
entries need not reduce peak memory when groups are packed for
many query blocks in parallel.

## Verification and reproduction

The initial check matched all 10,240 historical spelling scores
exactly, covering every early policy and late Dense. The smallest
late Dense count was 103, above the required 80. Changing the input
from the target onward left earlier pilot logits unchanged. At the
edited position, the maximum absolute change across logits was
at least 9.82 in each case. Twelve direct FP64 checks differed by
at most 0.00000311. Independent pilot scoring agreed within
1.5 × 10⁻¹³ bits. Layout checks covered every group and count,
including padding. Reloaded models and an independent CPU log
likelihood calculation reproduced all 8,192 late candidate scores
within 0.000001. A separate CPU audit verified decisions, timing
ratios, costs, subgroups and paired intervals. Four dedicated
tests passed. The open stories and checkpoints have been reused.
The closed exam remained sealed.

Use the original TinyStories `data01.json`, the F146 stream
cache, the topic Python environment and archived dependencies
listed in the [Makefile](Makefile). From this directory use a
fresh output path and set `CACHE` to the absolute cache path.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Review the setup checks before running the main comparison in
the same shell. Verification includes the CPU audit.

```sh
make run verify
```
