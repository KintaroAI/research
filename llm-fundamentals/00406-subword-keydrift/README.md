# F406 · A readable archive can still lose its search keys

**Original keys failed. Refresh passed.** [Plan](../tasks/00394-subword-keydrift.md)
· [Checks](../tasks/00394-subword-keydrift.json) · [Extraction](../dev/subword_keydrift.py)
· [Search](../dev/keydrift_probe.py) · [Tests](../dev/test_subword_keydrift.py)
· [CPU audit](../dev/audit406.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00406/001_keydrift/verified.json)

[F396](../00396-subword-stableforecast/README.md)'s Practice decoder
read **1,920 of 2,048 old records** exactly. Yet a new quotation
found its record first only **11.58%** of the time with the old index,
down from **24.80%** before learning. Rebuilding the index from those
old roots raised retrieval to **39.38%**, close to **39.51%** with
access to all the original text.

Keeping the tree fixed also left a problem. Updating the projection
that turns tree messages into search keys lowered retrieval against
the original index to **16.96%**, even with identical tree messages.

## One quotation, three indexes

Use the same 2,048 open F396 records in two consecutive banks of
1,024. Each 64-subword record supplies four independent 16-subword
inputs, for 8,192 queries. Each query must find its own record.
A full cosine scan sees only the 128-coordinate projected quotation
key. The record key is the normalized mean of four projected keys,
following [F361](../00361-subword-shortcut/README.md) and
[F364](../00364-subword-reencode/README.md). The quoted piece is
literally one of the four components before the model changes.
Random top one averages 0.098%.

Start with [F354 Split](../00354-subword-relative/README.md).
Compare [F373 Both](../00373-subword-scales/README.md), which learned
forecasts at two levels, with F396 Practice and Fixed. Practice also
rehearsed the old reading format on current training passages.
Fixed only trained the forecast components, including the key head.

For each continuation, encode the quotes with its current tree and
projection. **Saved** searches the original Split index, reconstructed
with the frozen writer as if saved at write time. **Fresh** makes a new
index from the original text. **Refresh** decodes the old roots with
the current reader, then re-encodes the returned IDs to make the index.
Only the old roots enter this operation. They stay unchanged.

The joint column requires both ranking first and reading all 64
subwords exactly. Fresh uses its own new roots for that test. All
other methods use old roots. The last column counts how many of the
2,032 originally successful lookups still win.

| Query and index | Top one / 8,192 | Top one | Top ten | Joint | Kept / 2,032 |
|---|---:|---:|---:|---:|---:|
| Initial · Split on Split | 2,032 | 24.80% | 57.09% | 22.47% | 2,032 |
| Initial with keys cycled one row | 6 | 0.07% | 0.98% | 0.07% | 0 |
| Both · Saved | 944 | 11.52% | 37.84% | 0% | 639 |
| Both · Fresh | 3,206 | 39.14% | 74.13% | 36.00% | 1,537 |
| Both · Refresh | 307 | 3.75% | 16.88% | 0% | 141 |
| Practice · Saved | 949 | 11.58% | 38.27% | 10.78% | 633 |
| Practice · Fresh | 3,237 | 39.51% | 74.00% | 36.65% | 1,553 |
| Practice · Refresh | 3,226 | 39.38% | 73.93% | 36.85% | 1,554 |
| Fixed · Saved | 1,389 | 16.96% | 47.51% | 15.50% | 1,103 |
| Fixed · Fresh | 2,329 | 28.43% | 61.76% | 25.52% | 1,708 |
| Fixed · Refresh | 2,304 | 28.12% | 61.63% | 25.45% | 1,692 |

Practice Saved kept only **31.15%** of the original wins. Refresh
kept **76.48%**. A higher total can still hide lost lookups.
Both illustrates the risk in rebuilding. Its current decoder could
read zero old roots exactly. Refresh cost 7.78 percentage points
[6.84, 8.73] versus keeping its original index. Fixed gained 11.17
points [10.29, 12.05] by refreshing.

## Practice against the registered thresholds

The differences below are percentage points in top-one retrieval.
Intervals pair 5,000 bootstrap samples of records within each bank,
keeping the four quotes together. Seed 4061. They condition on the
same two banks and the same frozen checkpoints.

| Difference | Estimate | 95% interval |
|---|---:|---:|
| Saved minus Initial | −13.22 | [−14.22, −12.20] |
| Saved minus Fresh | −27.93 | [−29.09, −26.76] |
| Refresh minus Saved | +27.80 | [26.60, 28.97] |
| Refresh minus Fresh | −0.13 | [−0.28, 0.01] |
| Refresh gain beyond 80% of the Fresh gap | +5.45 | [5.18, 5.72] |

Saved missed both five-point tolerances and the 20% absolute floor.
Refresh recovered **99.52%** of the gap to Fresh and passed its
two-point tolerance. Finding and reading a record exactly after
refresh still succeeded on only **36.85%** of all quotes.

## Where compatibility broke

Keep the original index. Change only the quote encoder. Tree uses the
current tree and Split projection. Head uses the Split tree and current
projection. The two changes together produce Saved. The cosine column
compares the original and current quote keys. Read counts refer to
entire records out of 2,048.

| Version | Tree only | Head only | Both changes | Mean cosine | Old reads | New reads |
|---|---:|---:|---:|---:|---:|---:|
| Split | 24.80% | 24.80% | 24.80% | 1.000 | 1,870 | 1,870 |
| Both | 10.86% | 9.84% | 11.52% | .685 | 0 | 1,881 |
| Practice | 13.00% | 11.23% | 11.58% | .689 | 1,920 | 1,900 |
| Fixed | 24.80% | 16.96% | 16.96% | .814 | 1,870 | 1,870 |

Both parts moved enough to matter for Practice. These substitutions
can interact. Their losses do not add. Fixed provides the cleanest
check because the complete tree stayed identical. The two projection
choices reproduce Initial and Fixed Saved down to all ten ranks.

## Previously readable records and ambiguous quotes

Keep every candidate in every scan. The first two columns restrict
scoring to 7,480 quotes from the 1,870 initially readable roots.
The last column independently excludes 79 quotes found at any offset
in a second record in the same bank. No first-place ties occurred.

| Query and index | Initially readable · first | Initially readable · joint | Unique · first / 8,113 |
|---|---:|---:|---:|
| Initial | 24.61% | 24.61% | 24.91% |
| Both · Saved | 11.44% | 0% | 11.64% |
| Both · Fresh | 38.89% | 37.45% | 39.46% |
| Both · Refresh | 3.72% | 0% | 3.77% |
| Practice · Saved | 11.46% | 11.32% | 11.70% |
| Practice · Fresh | 39.22% | 38.02% | 39.82% |
| Practice · Refresh | 39.14% | 38.58% | 39.69% |
| Fixed · Saved | 16.98% | 16.98% | 17.05% |
| Fixed · Fresh | 27.95% | 27.95% | 28.63% |
| Fixed · Refresh | 27.87% | 27.87% | 28.32% |

Top one varied more by quotation position than by bank.

| Practice | First quarter | Second | Third | Fourth | Bank 1 | Bank 2 |
|---|---:|---:|---:|---:|---:|---:|
| Saved | 8.15% | 14.79% | 15.23% | 8.15% | 11.57% | 11.60% |
| Fresh | 29.10% | 49.71% | 49.95% | 29.30% | 39.50% | 39.53% |
| Refresh | 29.05% | 49.61% | 49.80% | 29.05% | 39.31% | 39.45% |

## Costs, verification and limits

Refresh requires reading every root and running another encoding pass.
These scans used FP16 child keys, FP64 means and FP64 similarity.
A cached FP16 mean would add 256 bytes to a 1,024-byte root, versus
112 bytes for 64 packed IDs. Rounding the mean for storage is untested.
The reused open records measure literal quotation retrieval. They
cannot establish semantic retrieval, future prediction or continued
compatibility after another update.

The first qualification attempt stopped because the 32-quote helper
and the 128-child write batches produced slightly different keys
under BF16 arithmetic. No ranking results were used to resolve it.
Using 128 independent quotes per batch restored exact agreement on
all 8,192 quotes in all four models. Reversing quote order or changing
the other three pieces did not affect the retained piece. The
unchanged equality check passed. Refresh also reproduced every
Fresh key for every perfectly decoded record. Changed competitors
can still affect retrieval.

Use code `d9110da7` with the [Makefile](Makefile) on a 3090 and F257,
F354, F373 and F396 archives. Five tests passed. All eight qualification
checks passed on the corrected setup. Initial cleared 20% overall,
15% per bank and 10% per position, with 0.07% after cycling the keys.
The run spent 25.31 seconds extracting and checking all versions and
9.20 seconds ranking 17 conditions under shared load. Full replay
matched every saved array. An independent CPU audit verified 139,264
top tens, all subgroups, 15 paired intervals and both decisions.
No new training or closed data.

```sh
export OUT=$(mktemp -d)
make test preflight
# Review setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
