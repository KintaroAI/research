# F338 · How small can the routing messages be?

**Complete · Four formats passed the width-eight screen**
· [Plan](../tasks/00326-subword-tinyindex.md)
· [Runner](../dev/subword_tinyindex.py) · [Messages](../dev/tinyindex_wire.py)
· [Metrics](../dev/tinyindex_probe.py) · [Tests](../dev/test_subword_tinyindex.py)
· [Audit](../dev/audit338.py) · Code `4985ba61` · `exp/00338`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00338/001_tinyindex/verified.json)

**48 bytes per parent retained 98.76% of [F336](../00336-subword-beam/README.md)'s
recall.** The search read 4,896 bytes of parent and leaf messages, down
from 81,024. The leaf dictionary also decoded the parents. At 64 bytes,
keeping just the signs of the 512 coordinates retained 96.02% of recall
and needed **no dictionary access for the parents**. This is a good
candidate when table access is expensive.

## What changed

Keep the two F336 Grouped trees, each with 384 leaves and 254 scored
interior nodes. Store and reopen actual byte arrays. Search sees the
packed query, visited messages, wiring and shared decoding tables.
Word and group labels enter evaluation only after routing.

* **Half** replays the FP16 parents exactly. Smaller encoders start
  from those same vectors, normalized after rounding.
* **Fit** uses [F286](../00286-subword-keyrate/README.md)'s frozen
  Synopsis dictionaries. Pick the nearest center in each of 2, 8
  or 32 fields. Pack 12 bits per field. Concatenate the corresponding
  vectors and normalize before comparing with the decoded query.
  Fit48 uses the same dictionary as the leaves.
* **Sign** projects query and parents onto 24, 96 or 384 fixed random
  directions from F286. Pack the signs and count agreements.
* **Q** packs all 512 coordinates with one, two or three bits each.
  Q64 stores signs directly. Q128 distinguishes small from large
  magnitudes. Q192 has four magnitude levels. Decode and normalize for
  the query dot product. No per-node scale or side information.

Score only the children of retained nodes. Keep up to eight across
each depth for the primary comparison. Seven steps cost 78 internal
comparisons and open 24 leaves. Every method uses the same leaf cosine.

## What remains of the nearest ten?

Each of 768 [F328](../00328-subword-fresh/README.md) queries searches
the 384 opposite-position stories. Then exclude the twelve occurrences
of the query noun. Recall measures overlap with the exact ten among
372 eligible candidates. Precision measures the fraction in the
intended group. Split ties, scoring missing places as zero. A full
scan gives 100% recall and 45.77% precision. Different neighbors can
be relevant.

| Parents | Recall | Share of Half recall | Precision | Screen |
|---|---:|---:|---:|---|
| Half | 64.19% | 100.00% | 46.80% | Reference |
| Fit3 | 54.75% | 85.29% | 48.85% | Miss |
| Sign3 | 26.03% | 40.55% | 34.91% | Miss |
| Fit12 | 57.96% | 90.28% | 49.78% | Inconclusive |
| Sign12 | 41.20% | 64.18% | 40.56% | Miss |
| **Fit48** | **63.40%** | **98.76%** | **48.63%** | **Pass** |
| Sign48 | 53.45% | 83.27% | 43.92% | Miss |
| Q64 | 61.64% | 96.02% | 46.72% | Pass |
| Q128 | 63.58% | 99.05% | 46.84% | Pass |
| Q192 | 64.39% | 100.30% | 46.97% | Pass |

Fit48 reached 63.40% recall [61.99, 64.71], down 0.79 points
[0.23, 1.35] from Half. Precision was 48.63% [46.55, 50.77],
up 1.84 points [1.17, 2.50]. Q64 lost 2.55 recall points
[1.91, 3.18] with a precision change of −0.08 [−0.77, 0.61].
Q192 changed recall by +0.20 [−0.18, 0.59].

Require at least 90% of Half recall, precision within ±3 points and
under 18,432 address bytes. Use 5,000 paired bootstrap resamples of
whole galleries by orientation. Brackets are descriptive 95% intervals.
For the screen use the lower tail at 0.05/(9 × 3) for each signed
margin. Fit48 cleared the recall threshold by at least 4.81 points
and the two precision boundaries by 3.85 and 0.22. Fit12 cleared all
point thresholds. Its adjusted margins were −1.08 for recall and
−1.34 against the *upper* precision limit. The latter reflects a
possible increase above the prespecified range. This conservative
screen has only about nine draws in its lower tail. Results condition
on two shared trees and a reused panel.

Scrambling only the wiring used to make the summaries reduced recall
to 6.15% for Fit48 and 6.32% for Q128. With 102 comparisons F336's
source-order tree reached 27.41% and its uniform random sample of
102 leaves reached 26.16%.

## What the packets save

“Bank” includes 384 leaf packets, 254 parents and 768 bytes of leaf
order. “Addresses” counts the 78 visited parent and 24 leaf packets,
or all 384 leaf packets for the full scan. Charge logical FP16
dictionary references per query without discounting cache hits.

| Format | Bank bytes | Addresses | Dictionary bytes | Addresses + dictionary |
|---|---:|---:|---:|---:|
| Full scan of 384 keys | 18,432 | 18,432 | 393,216 | 411,648 |
| Half | 279,296 | 81,024 | 24,576 | 105,600 |
| Fit3 | 19,962 | 1,386 | 104,448 | 105,834 |
| Sign3 | 19,962 | 1,386 | 24,576 | 25,962 |
| Fit12 | 22,248 | 2,088 | 104,448 | 106,536 |
| Sign12 | 22,248 | 2,088 | 24,576 | 26,664 |
| Fit48 | 31,392 | 4,896 | 104,448 | 109,344 |
| Sign48 | 31,392 | 4,896 | 24,576 | 29,472 |
| Q64 | 35,456 | 6,144 | 24,576 | 30,720 |
| Q128 | 51,712 | 11,136 | 24,576 | 35,712 |
| Q192 | 67,968 | 16,128 | 24,576 | 40,704 |

Fit48 cuts stored bytes versus Half by about 8.9×, but its bank still
occupies 1.70× a scan's leaf keys. Its 102 decoded vectors require
3,264 field lookups of 16 FP16 values each. Counting those bytes puts
Fit48 **above Half**. Q64 decodes just 24 dictionary vectors.
All passing formats cost less than a direct scan under the same
dictionary accounting. All exceed 18,432 bytes once dictionary
references are included.

All methods share the 4 MiB leaf dictionary. Fit3 and Fit12 each need
an additional 4 MiB dictionary. Fit writes compare a parent to 4,096
centers in every field, 2,097,152 coordinate products per parent
before selection. Q writes quantize 512 coordinates. These costs and
the earlier F336 grouping are offline.

Sign3, Sign12 and Sign48 add projection matrices of 48, 192 and 768 KiB
outside the table. Apply the matrix once per parent offline and once
per query. Sign48 needs 196,608 coordinate products before 78 packed
comparisons, followed by 12,288 leaf products. An entire direct scan
has 196,608 coordinate products. Half, Fit and Q use 52,224 for query
dot products, before decoding, normalization and ranking.

Excluded common costs include the 48-byte query and its 1,024 bytes of
dictionary references, the encoder and any original text. The width-eight
search also indexes 24 positions in the leaf order, another 48 bytes.
The CPU runner can share repeated decodes among 16 simultaneous queries.
Temporary vectors, sorting and actual memory traffic depend on implementation.

## An exact scan can reuse a query too

For each field, precompute the query's inner product with each
dictionary entry. Unpack all leaf keys, sum the 32 selected products
and divide by the square root of the summed squared field norms.
Alternatively, list only occupied IDs when building the index and
project just those entries. Both matched direct decoding on all
294,912 query-candidate scores within 1e−12, top-ten memberships and
precision.

| Query table | Entries | Coordinate products | Dictionary bytes | Offline occupied IDs |
|---|---:|---:|---:|---:|
| Every entry | 131,072 | 2,097,152 | 4,194,304 | — |
| Occupied, bank 0 | 9,834 | 157,344 | 314,688 | 19,668 bytes |
| Occupied, bank 1 | 9,830 | 157,280 | 314,560 | 19,660 bytes |

Occupied lists also store 66 bytes of offsets. The runner processes
one field at a time. Each entry needs one product and one squared norm
as FP64 values, 16 bytes of logical table data, with norms shared across
queries. Both scans read 18,432 address bytes and gather 24,576 table
values per query (196,608 bytes). Projecting the full dictionary costs
more arithmetic at this bank size than direct decode. Occupied-only
projection saves about 20% of direct decode's coordinate products,
with additional indexing and accumulation.

## Varying the width

| Width | Parents + leaves | Half recall | Fit48 | Sign48 | Q64 | Q128 | Q192 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 + 3 | 6.78% | 6.43% | 6.22% | 6.71% | 6.86% | 6.67% |
| 2 | 26 + 6 | 13.71% | 13.14% | 12.33% | 13.53% | 13.70% | 13.65% |
| 4 | 46 + 12 | 31.25% | 31.59% | 27.59% | 30.43% | 30.92% | 31.29% |
| 8 | 78 + 24 | 64.19% | 63.40% | 53.45% | 61.64% | 63.58% | 64.39% |
| 16 | 126 + 48 | 86.34% | 83.67% | 76.28% | 84.69% | 86.04% | 86.26% |
| 32 | 190 + 96 | 96.82% | 94.92% | 90.77% | 95.57% | 96.59% | 96.65% |
| 64 | 254 + 192 | 99.66% | 99.41% | 98.16% | 99.53% | 99.73% | 99.75% |
| 128 | 254 + 384 | 100% | 100% | 100% | 100% | 100% | 100% |

At width 32, Q64 reached **95.57%** recall and 46.34% precision
on 286 comparisons, 16,768 address bytes and 115,072 bytes including
dictionary references. At width 16 it reached 84.69% recall on 174 comparisons
and 10,368 address bytes. Larger banks and timed queries are the
next test. Balanced trees and a fixed width give logarithmic growth
in comparisons, with no guarantee of a speedup or recall at scale.

## Verify and reproduce

Eight unit tests passed. Qualification matched the width-eight F336
paths and both exact scans. Every method recovered the direct search
at width 128. CPU replay matched the score file byte for byte. An
independent implementation decoded the physical packets, rechecked
quantization, reconstructed paths and recounted costs, metrics and
intervals. The closed exam stayed sealed.

Use this directory, the [archived inputs](Makefile) and NumPy 2.4.2.
Four CPU threads were configured and the address space was capped at
12 billion bytes per process.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00326-subword-tinyindex.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
