# F336 · Grouping leaves for selective search

**Complete · Passed at width eight** · [Plan](../tasks/00324-subword-beam.md)
· [Runner](../dev/subword_beam.py) · [Index](../dev/beam_index.py)
· [Scores](../dev/beam_probe.py) · [Tests](../dev/test_subword_beam.py)
· [Audit](../dev/audit336.py)

**At 102 vector comparisons per query, the grouped tree recovered 64.19%
of the ten nearest passages.** Source order recovered 27.41% with identical
search. The new list still contained 46.80% passages from the intended
category against 45.77% for the reference scan. Offline grouping improved
routing. The stored internal vectors substantially increased memory.

## Same messages, different neighbors

Use [F331](../00331-subword-neighborhood/README.md)'s 48-byte Synopsis
dictionary addresses on [F328](../00328-subword-fresh/README.md).
Each of 768 queries searches 384 opposite-position excerpts. Remove
occurrences of the same noun **after** routing and before scoring the
top ten. No words or categories enter the index. Missing results score zero.

Keep the records in shard and story order or randomly permute them.
To build **Grouped**, pick separated seeds, split a node into equal
halves by relative cosine similarity, then repeat four times with the
new means. Recurse. Store unit-normalized sums of descendants in FP16.
**Miswired** assigns unrelated vectors to these summaries and keeps
the real leaves in place.

At each depth score the children of the retained parents. Keep the
best B across that level. After seven binary decisions, open three
leaf keys for each surviving branch. Compute cosine from only their
packed codes. No flat scores are consulted during this choice.

| B | Internal + leaves | Grouped recall | In order | Flat subset at same cost | Grouped precision |
|---:|---:|---:|---:|---:|---:|
| 1 | 14 + 3 | 6.78% | 3.95% | 4.40% | 5.23% |
| 2 | 26 + 6 | 13.71% | 7.36% | 8.03% | 9.97% |
| 4 | 46 + 12 | 31.25% | 14.48% | 14.51% | 24.15% |
| **8** | **78 + 24** | **64.19%** | **27.41%** | **26.16%** | **46.80%** |
| 16 | 126 + 48 | 86.34% | 49.96% | 45.51% | 47.10% |
| 32 | 190 + 96 | 96.82% | 79.22% | 74.38% | 46.13% |
| 64 | 254 + 192 | 99.66% | 96.52% | 100% | 45.78% |
| 128 | 254 + 384 | 100% | 100% | 100% | 45.77% |

Recall counts overlap with the ten that full search would return.
Precision asks what fraction belong to the marked category. Ties split
credit. With a budget below ten leaves, perfect recall is impossible.
The random flat control caps its comparisons at 384.

## What the result costs

At the primary width of eight, recall was 64.19% [62.86, 65.47].
The gain over source order was 36.78 points [35.33, 38.22]. Random
order scored 27.72%, scrambled summaries 6.15%, and a random 24 leaves
6.25%. Precision cleared the required 85% of the full gain over chance
by 6.43 points [5.65, 7.22]. Use F328's 5,000 paired gallery draws.
These intervals condition on two shared trees and one open panel.
Different neighbors can have the same group label, so the small
precision increase cannot establish better rankings in general.

* Each tree stores 384 × 48 = 18,432 leaf bytes plus 254 × 1,024 =
  260,096 internal bytes and 768 bytes of leaf ordering. Its total is
  **279,296 bytes**, over 15 times the flat leaf address store. The
  4 MiB dictionary, writer and any original text are additional shared
  costs. At width eight, 78 internal reads and 24 leaf keys alone
  reference 81,024 bytes, even before dictionary access. Scanning all
  packed leaf keys would reference just 18,432 bytes.
* Search scores O(B log N) nodes at fixed beam width B in this balanced
  design. FP16 internal summaries are converted for scoring. The
  implementation materializes keys only for visited leaves in the
  query path. The reference checks decode all messages separately.
  At B=64 a direct full scan is already cheaper by vector count.
* The groupings use the entire candidate bank offline. Each of seven
  levels uses two seed selections and five projections per record plus
  sorting and centroid accumulation. Sorting each split costs up to
  O(N log² N) comparisons across levels. We measured neither streaming
  insertion nor a speedup. The test is semantic matching across distinct
  stories. Source order has little inherent structure. In a coherent
  text stream, neighboring passages might already be similar.

Test compressed interior addresses or inexpensive centroid sketches
before using this design at scale. Evaluate recall and the desired task
independently.

## Verification

Code `8da9cced` · `exp/00336` · [Scores](/home/user/data/research/llm-fundamentals/exp_00336/001_beam/verified.json).
Use F286, F328 and F331's archives on CPU with a new directory.
The four unit tests and full suites passed. Every exhaustive path
recovered the flat scores. Replay and a separate CPU decoder reproduced
both banks, visited nodes, selected IDs, measures and decisions.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json against the requirements and admit before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
