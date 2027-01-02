# F634 · How small can we make a passage key?

[Explore the storage trade-off](/home/user/data/research/llm-fundamentals/exp_00634/001_codes/index.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00634/001_codes/) · [Plan](../tasks/00622-e5-codes.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Use direct four-bit coordinates as the compact reference.** They kept
8,109 of 8,154 successful top-four lookups (99.45%) in 388 bytes per
passage, including the scale. Opening 16 original vectors after that
search recovered all 8,154. With a tighter storage budget the 32-byte
product codes kept 7,596 (93.16%) before reopening. Both passed the
7,339 target. **A single ID failed** with only 3,090. That dictionary
also took more space here than the entire original table.

## What survived

We compressed only the passage keys, leaving questions, eligible
addresses and tie order fixed. Each query has one designated answer
window. Kept counts the same previously correct queries. Lost and gained
show why comparing totals alone can hide damage. The last two columns
use exact vector scores for the 16 shortlisted originals.

| Key | Kept / 8,154 | Retained % [95% CI] | Lost | Gained | Hits at 4 / 8 / 16 | Kept after reopening | Total after reopening |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 8154 | 100.00 [100.00, 100.00] | 0 | 0 | 8154 / 8279 / 8360 | 8154 | 8154 |
| ID | 3090 | 37.90 [33.26, 42.43] | 5064 | 19 | 3109 / 4250 / 5510 | 5438 | 5476 |
| Byte | 8151 | 99.96 [99.92, 100.00] | 3 | 4 | 8155 / 8279 / 8360 | 8154 | 8154 |
| Nibble | 8109 | 99.45 [99.23, 99.63] | 45 | 16 | 8125 / 8268 / 8350 | 8154 | 8154 |
| IDByte | 8154 | 100.00 [100.00, 100.00] | 0 | 0 | 8154 / 8278 / 8359 | 8154 | 8154 |
| IDNibble | 8142 | 99.85 [99.75, 99.94] | 12 | 12 | 8154 / 8278 / 8361 | 8154 | 8154 |
| PQ | 7596 | 93.16 [92.00, 94.35] | 558 | 27 | 7623 / 7983 / 8210 | 8070 | 8083 |
| IDPQ | 6443 | 79.02 [76.57, 81.58] | 1711 | 24 | 6467 / 7166 / 7690 | 7579 | 7604 |
| Broken | 2595 | 31.82 [29.08, 34.70] | 5559 | 51 | 2646 / 3710 / 4892 | 4786 | 4840 |

One ID from 4,096 choices put up to 70 different records at one point.
Almost three fifths of the queries tied at the cutoff. A tie is resolved
by original pool order. Even with 16 originals, only 5,438 of the old
successes could be recovered. Byte and Nibble quantize each row directly
to signed 8 or 4 bits per coordinate. PQ chooses one of 256 centers for
each of 32 blocks of 24 coordinates. The ID variants store a coarse ID
plus that encoding of the difference. Broken moves the byte residual one
record forward, holding cost and the coarse center fixed.

**Do residuals help?** Paired over 44 articles, IDNibble kept 33 more
than Nibble (+0.405 percentage points, 95% interval +0.237 to +0.603).
IDByte kept three more than Byte (+0.037 points, 0 to +0.079). Only
the first cleared the positive lower bound. IDPQ lost 14.14 points
versus PQ (−15.92 to −12.29) despite higher mean reconstruction cosine.
The 20,000 shared cluster bootstrap draws use seed 634. The intervals
describe these articles for a single dictionary fit.

## Storage and work

| Key | Bytes per record | Dictionary bytes | Total bytes | Smaller than Raw from | Distinct payloads | Largest group |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 3072 | 0 | 8,153,088 | — | 2654 | 1 |
| ID | 2 | 12,582,912 | 12,588,220 | 4099 | 1011 | 70 |
| Byte | 772 | 0 | 2,048,888 | 1 | 2654 | 1 |
| Nibble | 388 | 0 | 1,029,752 | 1 | 2654 | 1 |
| IDByte | 774 | 12,582,912 | 14,637,108 | 5476 | 2654 | 1 |
| IDNibble | 390 | 12,582,912 | 13,617,972 | 4692 | 2654 | 1 |
| PQ | 32 | 786,432 | 871,360 | 259 | 2654 | 1 |
| IDPQ | 34 | 13,369,344 | 13,459,580 | 4401 | 2654 | 1 |
| Broken | 774 | 12,582,912 | 14,637,108 | 5476 | 2654 | 1 |

Smaller counts the first number of records at which payload and dictionary
together beat the original 3,072 bytes per record. The ID occupies two
bytes. None of the residual versions saves space over direct coding at
the same precision. The direct four-bit table takes 12.6% of raw here,
the product codes 10.7% including their book. Charge source text,
addresses, query embeddings, model weights, container overhead and any
index or saved versions separately. A full decoded table needs another
8,153,088 bytes per method when materialized, before ranking buffers.
The optional rerank requires access to the original 8,153,088 bytes and
adds 135,024 exact scores to 8,641,536 full-width scores per method.
Storage results give no search speed guarantee.

| Key | Mean cosine to original | Tied at cutoff | Shared addresses / 33,756 | Encode s | Decode ms | Rank s |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1.000000 | 0 | 33756 | 0.002 | 1.33 | 0.81 |
| ID | 0.850526 | 4990 | 8225 | 0.423 | 9.64 | 0.87 |
| Byte | 0.999957 | 0 | 33549 | 0.004 | 10.57 | 0.81 |
| Nibble | 0.986043 | 0 | 30092 | 0.008 | 33.07 | 0.81 |
| IDByte | 0.999991 | 0 | 33683 | 0.429 | 10.93 | 0.81 |
| IDNibble | 0.997108 | 0 | 32047 | 0.431 | 34.67 | 0.81 |
| PQ | 0.888042 | 0 | 21451 | 0.108 | 12.63 | 0.80 |
| IDPQ | 0.893876 | 0 | 16808 | 0.516 | 11.91 | 0.81 |
| Broken | 0.782419 | 0 | 7925 | 0.423 | 10.93 | 0.81 |

Shared addresses counts overlap with the four original addresses, in
any order. Times are single observations on 2,654 keys and 8,439
queries. CPU scoring used six workers and float64 accumulation.
Encoding each coarse ID compares against 4,096 centers of width 768.
Each product assignment compares against 8,192 centers of width 24.
IDPQ pays both costs. Byte and Nibble use only a per-row scale.

## Fit and qualification

Use the [F619](../00619-e5-routing/README.md) frozen E5-base-v2 data,
120 WordPieces with eight overlap. The three 1,024-key pools have 3,243,
3,278 and 1,918 queries. Seed 621 fixes placement. The last pool
wraps to fill its distractors. The 2,654 distinct windows come from
44 previously evaluated SQuAD articles. Selection used answer spans.
Only the 22,530 training vectors enter fitting. There is no fit to
questions or tuning on the 2,904 development vectors.

All 16 [admission checks](../dev/e5_memory/codes_gate.py) passed.
Raw reproduced all 8,439 original top fours, including 8,154 successes.
Swapping cues across articles kept just three hits. Toy fits exercised
ties, empty centers, packed signs and decoding without originals.

The [dictionary fit](../dev/e5_memory/codes.py) ran 20 Lloyd updates per
book, using one RTX 3090 and CPU reductions. Seeds 634 and 635 set initial
coarse and product centers. The last assignment before each final update
had no ties or empty centers. Mean coarse cosine moved from 0.85552 to
0.91414. Direct product mean squared distance per block moved from
0.008234 to 0.006078 and residual from 0.004143 to 0.003341. The fit
used 1,845,657,600 coarse scores plus 92,282,880 to form residuals,
and 3,691,315,200 low-dimensional distances per product fit. It took
7.37 seconds, including 3.55 seconds preparing residuals, with
382,774,784 peak allocated device bytes.

## Reproduce

Plan `3e0f615a`, checks `40b4ac3e`, [ranking](../dev/e5_memory/codes_data.py)
and [measurement](../dev/e5_memory/codes_score.py) `41fc7145`,
[fit runner](../dev/e5_memory/codes_fit.py) and browser `176cc5b3`,
[independent CPU audit](../dev/e5_memory/codes_audit.py) `777a4371`.
With the project environment and F619 archive in their default locations run

```sh
make -C llm-fundamentals/00634-e5-codes all OUT="$(mktemp -d)"
```

The audit independently verified assignments, decoded vectors, storage,
rankings, reranks and paired intervals. The development suite passed
before and after. The offline browser passed five widths from 320 to
1,200 pixels. The saved `books.npz` SHA-256 is
`56cac84701838e0a08b6db62b0cde5f72a1d160fc277919baee5b3152aeadf9c`.
The study did not use the closed exam. It tests flat passage search.
A reader distinguishing who gave an object to whom, a recursive summary
and an evolving dictionary each require their own check.
