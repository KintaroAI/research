# F409 · Paired training text repairs part of an old search index

**The query map passed. Mapping the bank forward missed its target.**
[Plan](../tasks/00397-subword-keymap.md) · [Checks](../tasks/00397-subword-keymap.json)
· [Anchors](../dev/subword_keymap.py) · [Maps and scoring](../dev/keymap_probe.py)
· [Tests](../dev/test_subword_keymap.py) · [CPU audit](../dev/audit409.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00409/001_keymap/verified.json)

A single 128-by-128 matrix and offset raised top-one retrieval from
**11.58% to 19.48%**. It recovered **59.74% of the decline** from
24.80% before learning. The mapping needs no archive reads during
calibration. Both writers encoded the same recent training passages.

The map gives a limited repair. It kept 1,256 of the original 2,032
wins, up from 633. [F406](../00406-subword-keydrift/README.md)'s
full rebuild from old roots still reached **39.38%**. The map captured
only **28.41%** of the improvement available from that rebuild.

## Learn the correspondence on current passages

Freeze the original [F354 Split](../00354-subword-relative/README.md)
and newer [F396 Practice](../00396-subword-stableforecast/README.md)
checkpoints. Encode the first 2,048 clean 128-subword windows used
in Practice training. This gives 16,384 pairs of keys for identical
16-subword spans. The next 8,192 pairs are held out from calibration.
The writers had seen those passages in training.

Center both sets of raw keys, fit a map and restore the target mean.
Use FP16 model outputs and FP64 mapping and ranking. No target record,
report query, lookup score or archive message entered the fit.

* **Shift** adjusts only the mean of a new quote to match Split.
* **Orthogonal** fits the closest orthogonal transform by singular
  value decomposition, allowing reflections.
* **Ridge** fits a regularized linear map from new quotes to Split
  coordinates. Add 1% of the mean diagonal of the centered input
  Gram matrix to every diagonal entry. No tuning.
* **Reverse** fits the same regression from Split to Practice.
  Apply it to each stored unnormalized mean once and keep the
  current query. The affine map commutes with averaging components.
* **Wrong** and **ReverseWrong** shift the target side by 8,192
  rows before fitting. This preserves both sets of vectors and
  disrupts the pairings.

## Does it find and read the right record?

Each of 2,048 old records supplies four literal 16-subword quotes.
Search all 1,024 candidates in its bank by cosine. Each candidate
key averages the four projected child keys. Initial uses the older
writer on both sides. Saved uses current quotes and the original
index. Fresh rebuilds from original text. Refresh rebuilds from
current reads of the original roots. Each matches the corresponding
F406 result exactly.

All mapped searches use the current decoder on old roots. The joint
column requires top one and all 64 subwords read correctly. Initial
uses the old decoder. Fresh uses current roots. The last column
excludes the 30 queries present among the 16,384 calibration inputs.
Every candidate remains in both banks.

| Method | First / 8,192 | First | Top ten | Joint | Kept / 2,032 | First on 8,162 absent quotes |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 2,032 | 24.80% | 57.09% | 22.47% | 2,032 | 24.82% |
| Saved | 949 | 11.58% | 38.27% | 10.78% | 633 | 11.63% |
| Shift | 1,266 | 15.45% | 44.78% | 14.37% | 827 | 15.51% |
| Orthogonal | 1,531 | 18.69% | 50.57% | 17.53% | 1,021 | 18.76% |
| Ridge | 1,596 | **19.48%** | 50.99% | 18.32% | 1,256 | 19.54% |
| Wrong | 18 | 0.22% | 1.23% | 0.20% | 1 | 0.22% |
| Reverse | 1,658 | 20.24% | 53.78% | 18.87% | 1,006 | 20.31% |
| ReverseWrong | 24 | 0.29% | 2.16% | 0.27% | 11 | 0.29% |
| Refresh | 3,226 | 39.38% | 73.93% | 36.85% | 1,554 | 39.52% |
| Fresh | 3,237 | 39.51% | 74.00% | 36.65% | 1,553 | 39.66% |

Ridge saved 647 lookups on balance over Saved. Relative to Initial
it lost 776 earlier wins and added 340 different ones. Reverse won
62 more lookups in total than Ridge while preserving 250 fewer of
the original wins. There were no first-place ties.

## How much of the damage is reversible?

Differences are percentage points of top-one retrieval. Pair the four
quotes from each record and resample records within each fixed bank.
Use 5,000 percentile bootstrap draws with seed 4091.

| Difference | Points | Paired 95% interval |
|---|---:|---:|
| Initial minus Saved | 13.22 | [12.23, 14.22] |
| Ridge minus Saved | 7.90 | [6.98, 8.81] |
| Ridge gain beyond half the loss | 1.29 | [0.59, 2.01] |
| Ridge minus Wrong | 19.26 | [18.29, 20.25] |
| Ridge minus Shift | 4.03 | [3.16, 4.90] |
| Ridge minus Orthogonal | 0.79 | [−0.05, 1.61] |
| Ridge minus Initial | −5.32 | [−6.13, −4.50] |
| Ridge minus Refresh | −19.90 | [−20.95, −18.80] |
| Reverse minus Ridge | 0.76 | [−0.16, 1.68] |
| Reverse minus ReverseWrong | 19.95 | [18.90, 21.04] |

Ridge gained at least five points, recovered more than half the loss
and beat the displaced pairs. All three required lower bounds cleared
zero. The comparison with Orthogonal remains uncertain. Reverse
beat its displaced control but missed the required two points over
Ridge, and the interval includes zero.

Mean cosine on held-out anchor keys was .694 before mapping, .873
with Shift, .893 with Orthogonal, .974 with Ridge and .896 with
Reverse. Wrong scored .730 and ReverseWrong .568. Wrong exceeded the
unmapped cosine despite nearly eliminating retrieval. A high cosine
alone gives a poor test of compatibility with the bank.

## Costs, limits and reproduction

The stored FP64 query map takes 132,096 bytes including the offset.
It adds one dense projection per quote and can leave the original
bank untouched. Reverse instead visits each unnormalized mean once.
Full Refresh requires decoding and re-encoding every record. All
methods still scan the complete bank. Both writers are required for
calibration. Timing under shared load was 5.19 seconds for anchor
extraction and fit after preparing the schedule, and 5.40 seconds
for all ten ranking conditions. These timings exclude verification.

This is one writer change, one reused open panel, two banks and literal
quotations of the target records. The intervals condition on the fixed
banks and fitted maps. The test cannot establish semantic retrieval,
generalization to other writers or reliability after repeated changes.
The overlap check concerns the map inputs only.

Use `05c5d96c`, a 3090, the [Makefile](Makefile) and F406 archives
and dependencies. Five tests and all seven setup checks passed. Setup
replayed the training schedule, verified projected keys and old reads,
and reproduced four reference searches. Full replay matched the six
maps, all raw arrays and decisions. An independent CPU audit rebuilt
the 3,072 training windows from bytes, checked the fitting equations,
81,920 top tens, membership, 13 paired intervals and both decisions.
No changes to model weights or use of closed data.

```sh
export OUT=$(mktemp -d)
make test preflight
# Review setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
