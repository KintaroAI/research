# F224 · A full read at the final layer after 6,144 extra bytes

**Negative on the explicit request** · [Plan](../tasks/00212-last-retry.md)
· [Code](../dev/last_retry.py) · [Tests](../dev/test_last_retry.py)
· [Independent audit](../dev/audit224.py) · Source `3650d3ab` · `exp/00224`
· [Results](/home/user/data/research/llm-fundamentals/exp_00224/001_last/verified.json)

**The earlier gain disappeared.** After adding a real prefix,
four full final-layer reads recovered 13 and 17 of 128 medium
pairs, down from 110 and 107. Using just the last 640 keys gave
68 and 85 on the same late prompts. At far distances the full
request got 14 and 19 against 107 and 105 for Dense.

## Read the full prefix only when asked

Freeze the [F202](../00202-branch-long/README.md) models at 100,000
updates. Use the 8,192-byte [F221](../00221-name-place/README.md)
Late placements, including distracting text and all other earlier
names. Keep the gap at 256–511 or at least 640 bytes, 128 stories
per gap. A win requires the preferred complete spelling to follow
the changed earlier name in both versions. Score each candidate
letter from the preceding logits in FP32.

* **Dense** has its own fully trained weights. **Base** uses
  native Key throughout. **Last4** uses Base and replaces the
  attention output of four requested queries at the last layer.
  Those queries can see every raw key up through their own position.
* **WideLast4** restricts those same queries to 640 keys each.
  The earlier spelling is inside for medium and outside for far.
  The window removes many other keys too. Lower layers can still
  convey older information.
* **Ask4** uses all keys in all four layers on the same queries.
  Earlier changes propagate to later layers. Each policy gets
  the time immediately before the second spelling. This tells it
  neither name, the length nor where the first spelling occurred.

Each pair of figures gives starts 1461 / 1462. Early is the
[F219](../00219-native-retry/README.md) comparison on the 4090.
Late is on the 3090. Correct and other costs are mean bits per
complete spelling, lower is more probable. Same and Different
split by the two names' first letters. Prior counts stories
with a name already present in the added prefix.

| Gap | Reader | Early /128 | Late /128 | Correct bits | Other bits | Same | Different | Prior |
|---|---|---|---|---|---|---|---|---|
| medium | Dense | 97 / 95 | 121 / 124 | 2.46 / 2.46 | 14.18 / 13.06 | 83 / 84 of 85 | 38 / 40 of 43 | 89 / 91 of 94 |
| medium | Base | 13 / 14 | 13 / 14 | 5.28 / 5.38 | 6.10 / 6.77 | 5 / 11 of 85 | 8 / 3 of 43 | 4 / 11 of 94 |
| medium | Last4 | 110 / 107 | 13 / 17 | 7.69 / 8.03 | 8.63 / 9.13 | 5 / 4 of 85 | 8 / 13 of 43 | 4 / 3 of 94 |
| medium | WideLast4 | 110 / 107 | 68 / 85 | 3.84 / 3.68 | 8.25 / 8.77 | 46 / 59 of 85 | 22 / 26 of 43 | 44 / 60 of 94 |
| medium | Ask4 | 90 / 89 | 1 / 4 | 34.72 / 31.64 | 35.10 / 32.01 | 0 / 4 of 85 | 1 / 0 of 43 | 0 / 4 of 94 |
| far | Dense | 41 / 42 | 107 / 105 | 4.92 / 4.85 | 12.86 / 12.76 | 29 / 27 of 35 | 78 / 78 of 93 | 63 / 62 of 78 |
| far | Base | 17 / 10 | 7 / 2 | 7.11 / 7.65 | 7.68 / 7.87 | 0 / 1 of 35 | 7 / 1 of 93 | 5 / 2 of 78 |
| far | Last4 | 56 / 52 | 14 / 19 | 8.61 / 8.41 | 9.60 / 9.28 | 1 / 1 of 35 | 13 / 18 of 93 | 5 / 11 of 78 |
| far | WideLast4 | 4 / 12 | 12 / 5 | 7.31 / 7.31 | 8.07 / 7.82 | 0 / 0 of 35 | 12 / 5 of 93 | 3 / 3 of 78 |
| far | Ask4 | 26 / 22 | 4 / 5 | 27.70 / 26.60 | 28.10 / 27.00 | 0 / 3 of 35 | 4 / 2 of 93 | 4 / 4 of 78 |

Require Last4 to reach 80% of Dense's **count** and improve
on Base with a positive lower 95% bound at each distance on both
starts. The next table uses 5,000 shared whole-story draws. Gains
are percentage points. Correct cost is Last4 minus comparator
in bits. Negative values mean the correct name became more likely.

| Start | Gap | Comparator | Shared | Won | Lost | Gain [95%] | Correct cost change [95%] |
|---|---|---|---:|---:|---:|---|---|
| 1461 | medium | Base | 5 | 8 | 8 | +0.0 [-6.2, +6.2] | +2.42 [+1.95, +2.89] |
| 1461 | medium | Dense | 13 | 0 | 108 | -84.4 [-90.6, -78.1] | +5.23 [+4.79, +5.69] |
| 1461 | medium | WideLast4 | 11 | 2 | 57 | -43.0 [-51.6, -33.6] | +3.85 [+3.46, +4.24] |
| 1461 | medium | Ask4 | 0 | 13 | 1 | +9.4 [+3.9, +14.8] | -27.02 [-28.51, -25.54] |
| 1461 | far | Base | 1 | 13 | 6 | +5.5 [-0.8, +12.5] | +1.50 [+1.07, +1.91] |
| 1461 | far | Dense | 12 | 2 | 95 | -72.7 [-80.5, -64.1] | +3.69 [+3.18, +4.21] |
| 1461 | far | WideLast4 | 4 | 10 | 8 | +1.6 [-4.7, +7.8] | +1.30 [+0.97, +1.63] |
| 1461 | far | Ask4 | 1 | 13 | 3 | +7.8 [+2.3, +14.1] | -19.10 [-20.62, -17.59] |
| 1462 | medium | Base | 1 | 16 | 13 | +2.3 [-6.2, +10.9] | +2.65 [+2.13, +3.17] |
| 1462 | medium | Dense | 17 | 0 | 107 | -83.6 [-89.8, -77.3] | +5.58 [+5.09, +6.06] |
| 1462 | medium | WideLast4 | 12 | 5 | 73 | -53.1 [-62.5, -43.8] | +4.36 [+3.97, +4.75] |
| 1462 | medium | Ask4 | 0 | 17 | 4 | +10.2 [+3.1, +17.2] | -23.61 [-24.55, -22.62] |
| 1462 | far | Base | 0 | 19 | 2 | +13.3 [+7.0, +20.3] | +0.76 [+0.29, +1.21] |
| 1462 | far | Dense | 15 | 4 | 90 | -67.2 [-75.8, -57.8] | +3.56 [+3.00, +4.10] |
| 1462 | far | WideLast4 | 1 | 18 | 4 | +10.9 [+4.7, +18.0] | +1.10 [+0.73, +1.47] |
| 1462 | far | Ask4 | 0 | 19 | 5 | +10.9 [+3.9, +18.0] | -18.19 [-19.18, -17.16] |

All four comparisons missed the 80% target. A single positive
lower bound versus Base, on far pairs at the second start, went
along with a **higher** cost for the correct spellings. Last4
also raised correct costs on the other three comparisons.
Restricting the same intervention to a short suffix helped
on medium examples. This is compatible with competition from
extra keys. The test cannot distinguish distractors from shifts
in normalization, representations or attention weights.

## Cost on ordinary text

Use 32 report passages of 8,192 targets, rows 256–287. **Global**
reads every available key at every final-layer query. **Wide**
uses the last 640. Both keep the first three Key layers.
**Auto** uses only observed ASCII capitals after 256 prior bytes
to request three queries, starting with the prediction after the
capital. It accepts nonoverlapping bursts up to twice the ceiling
of log₂ of the length observed so far. **Delay64** moves the same
requests 64 queries later, clipping at the end.

At a fixed input these choices leave the last layer's keys and values
unchanged. Score Auto and Delay64 by selecting from Global and Base
offline. This is a teacher-forced diagnostic. It cannot measure how
the gate changes a generated trajectory. The last two columns give
loss on Auto's positions and their complement under each policy.
Changes versus Base use 5,000 paired draws of whole passages.

| Start | Reader | Bits/byte | Change [95%] | Top-one error | Change in points [95%] | Auto | Rest |
|---|---|---:|---|---:|---|---:|---:|
| 1461 | Dense | 0.75914 | +0.05926 [+0.05588, +0.06257] | 16.889% | +1.340 [+1.238, +1.446] | 0.438 | 0.762 |
| 1461 | Base | 0.69987 | +0.00000 [+0.00000, +0.00000] | 15.549% | +0.000 [+0.000, +0.000] | 0.419 | 0.703 |
| 1461 | Global | 1.13780 | +0.43793 [+0.43002, +0.44682] | 25.381% | +9.832 [+9.629, +10.036] | 0.520 | 1.144 |
| 1461 | Wide | 0.79331 | +0.09344 [+0.09090, +0.09588] | 17.746% | +2.197 [+2.094, +2.303] | 0.460 | 0.797 |
| 1461 | Auto | 0.70084 | +0.00096 [+0.00066, +0.00129] | 15.575% | +0.026 [+0.018, +0.035] | 0.520 | 0.703 |
| 1461 | Delay64 | 0.70157 | +0.00170 [+0.00140, +0.00200] | 15.585% | +0.036 [+0.025, +0.048] | 0.422 | 0.704 |
| 1462 | Dense | 0.75064 | +0.05368 [+0.04984, +0.05744] | 16.691% | +1.208 [+1.091, +1.322] | 0.431 | 0.754 |
| 1462 | Base | 0.69696 | +0.00000 [+0.00000, +0.00000] | 15.483% | +0.000 [+0.000, +0.000] | 0.416 | 0.700 |
| 1462 | Global | 1.09200 | +0.39504 [+0.38662, +0.40422] | 24.379% | +8.896 [+8.672, +9.128] | 0.501 | 1.098 |
| 1462 | Wide | 0.76384 | +0.06688 [+0.06390, +0.06983] | 17.136% | +1.653 [+1.548, +1.759] | 0.449 | 0.767 |
| 1462 | Auto | 0.69777 | +0.00081 [+0.00047, +0.00113] | 15.507% | +0.024 [+0.013, +0.034] | 0.501 | 0.700 |
| 1462 | Delay64 | 0.69837 | +0.00141 [+0.00110, +0.00172] | 15.510% | +0.027 [+0.014, +0.040] | 0.418 | 0.701 |

For error intervals use the same seed 224 and 5,000 draws of
32 row indices, taking the 2.5th and 97.5th percentiles of the
mean difference of the saved error flags. Auto selected
2,496 positions out of 262,144.

The ordinary increase was 0.43793 and 0.39504 bits per byte
if every final-layer query was reopened. The gated schedule
intervened on under 1% of positions and raised loss by 0.00096
and 0.00081. Both intervals exclude zero. This test measures
the cost of the gate on ordinary text. It does not show that the
gate finds distant questions.

## Attention accounting

Allocated query-key slots per head over all four layers on one
8,192-byte row. Name requests include the ordinary Key pass.

| Policy | Slots |
|---|---:|
| Base | 8,781,824 |
| Dense | 268,435,456 |
| Global | 73,695,232 |
| Wide | 12,091,392 |
| Auto | 9,420,800 |
| Delay64 | 9,420,800 |
| Last4 | 8,814,592 |
| WideLast4 | 8,784,396 |
| Ask4 | 8,912,896 |

Auto and Delay64 show hypothetical gated work. We actually
computed Dense, Base, Global and Wide, 363,003,904 slots combined.
The gated version scans the inputs and allows 26 three-query
requests, padding up to 78 extra reads. Auto used
2,677,542 legal extra pairs across all 32 rows per head.
Wide works on 32-query tiles with 672 allocated keys. WideLast4
gathers 643 keys for its four queries. Full attention at every
position in even one layer is quadratic. With fixed width, native
Key and a logarithmic number of full single-query reads have
O(n log n) total attention work.

The logical FP32 K/V payload for a full final layer is
16 MiB per row, 64 MiB for all layers. A hypothetical
640-position ring for the last layer alone needs 1.25 MiB.
These counts exclude working memory. No measured gated speedup.

## Verification

Pinned F219 and F221 records, verified both gap and initial
classes, direct FP64 sums, future edits and selective versus
parallel outputs. Checks on early controls cover Dense and Base
only. Those controls had zero paired flips and mean absolute
score differences below 0.000001 bits. Comparing Early and Late also changes history and device.
These are reused open stories. Recomputed every candidate and
ordinary byte score after reloading, checked the schedule and
audited the saved arrays and decisions on CPU. Seven focused
tests and the shared suite passed. The closed exam stayed sealed.

On the RTX 3090 with the archived inputs and F146 cache, run

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify audit
```
