# F481 · Indexing pairs kept all 221 source hits at half a million records

**All three decisions passed at 524,288 records.**
[Plan](../tasks/00469-subword-pairpost.md) · [Checks](../tasks/00469-subword-pairpost.json)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00481/001_pairpost/verified.json)
· [Index](../dev/pairpost_index.py) · [Runner](../dev/subword_pairpost.py)
· [Measures](../dev/pairpost_score.py) · [Tests](../dev/test_subword_pairpost.py)
· [CPU audit](../dev/audit481.py) · Source `e9982d01` · `exp/00481`

**Pair retained every source that exhaustive ranking placed
in the top eight and added one.** At a 608-visit limit,
[F479](../00479-subword-budgetpost/README.md)'s single-tag
search retained 107 of 221. Pair averaged 512 posting visits
and 5,190 total address probes including the dictionary and
rescoring. Full read 17,848 postings. Pair needed **3.76×**
as many address bytes as the single-tag index.

This recovers Full's limited success. The right passage
appeared in just **222 of 1,536** shortlists. Only 1,405
of the 1,536 ordered lists matched Full exactly. Neither
confidence nor next-token loss is measured.

## Why size mattered

Each record carries up to eight rare subword IDs chosen at
write time by [F471](../00471-subword-tags/README.md). Of
1,536 fixed 32-subword questions, 315 shared no tag with
the source, 610 shared one and 611 shared at least two.
Pair can retrieve only that last group through its index.
Many successes on a small bank depend on a single match.
Those disappear as distractors accumulate even with
unlimited reading.

| Records | Full top 8 | Full hits with one tag | Pair reached | Pair top 8 | Kept | Lost | Added | Hybrid top 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1,030 | 419 | 611 | 614 | 613 | 417 | 1 | 1,030 |
| 8,192 | 646 | 72 | 611 | 575 | 574 | 72 | 1 | 646 |
| 65,536 | 408 | 3 | 611 | 406 | 405 | 3 | 1 | 408 |
| 524,288 | 221 | 0 | 585 | 222 | 221 | 0 | 1 | 221 |

Each search fills a short list with unused low addresses
at zero score. At 1,024 this gave Pair three accidental
hits, two on single matches and one on a zero match.
There were no such hits at larger sizes. Of the largest
bank's 221 Full hits, 68 shared two tags, 105 shared
three and 48 shared four or more.

## Same cap, different routes

For every record, store its address under each unordered
pair of distinct saved IDs. A three-ID record contributes
three addresses. A query names every pair of distinct
letter-bearing IDs it contains. Order matching lists by
descending sum of fixed rarity weights, then by shorter
list and smaller IDs. Read until the cap, using evenly
spaced middle positions for the last partial list.
Rescore the distinct records by all eight saved tags.
Apply F479's exact score, tie order and padded completion.

Here are both 524,288-record banks with one labeled source
per question. Hybrid reserves up to three quarters of the
budget for pairs and spends the balance on short single-tag
lists. ShortPair uses list length first. Pair8 and Pair128
change the cap multiplier from 32 to 8 and 128.

| Method | First | Top 8 | Kept | Lost | Added | Same ordered list | Shared of 8 | Visits | Extra IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 109 | 221 | 221 | 0 | 0 | 1,536 | 8.00 | 17,848 | 0 |
| Rescore32 | 71 | 136 | 107 | 114 | 29 | 153 | 2.52 | 608 | 4,806 |
| Rescore128 | 111 | 224 | 202 | 19 | 22 | 506 | 5.35 | 2,431 | 19,120 |
| Pair | 110 | 222 | 221 | 0 | 1 | 1,405 | 7.83 | 512 | 3,785 |
| ShortPair | 109 | 221 | 221 | 0 | 0 | 1,464 | 7.84 | 512 | 3,734 |
| Hybrid | 110 | 221 | 220 | 1 | 1 | 1,333 | 7.75 | 608 | 4,517 |
| Pair8 | 112 | 230 | 214 | 7 | 16 | 795 | 6.75 | 151 | 1,143 |
| Pair128 | 109 | 221 | 221 | 0 | 0 | 1,526 | 7.97 | 885 | 6,339 |

Pair8 had the most hits, but pruning competitors promoted
16 other sources while losing seven Full hits. The larger
net count conceals changes. Secondary comparisons are
descriptive.

Pair's coverage was 14.45% [12.70%, 16.28%]. Its gain
over Rescore32 was 5.60 percentage points [4.10, 7.10],
with counts increasing from 60 to 108 and 76 to 114.
The paired difference from 90% of Full was +1.50 points
[1.30, 1.73]. Retention was 100% in all resamples since
there were no losses in this sample. The resampling
interval cannot reveal a loss mode absent here. These
are 5,000 paired resamples within each originating bank
with seed 4811. The same open banks informed the design.

## Cost and limits

| Records | Full visits | Pair visits | Pair probes | Missing probes | Pair bytes per bank | Single bytes per bank |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 42.2 | 3.1 | 276 | 268 | 337,142–337,538 | 89,156 |
| 8,192 | 287.8 | 15.7 | 554 | 549 | 2,282,092–2,283,106 | 433,220 |
| 65,536 | 2,227.7 | 115.3 | 1,596 | 1,592 | 15,421,640–15,424,220 | 3,185,732 |
| 524,288 | 17,848.2 | 512.0 | 5,190 | 5,183 | 94,627,132–94,663,750 | 25,205,564–25,205,828 |

Visit and probe means use the source-present condition
except the missing column. In the largest missing-source
control, Full averaged 17,849 visits. Pair read 511 and
matched 1,405 ordered lists, averaging 7.83 shared slots.
The half-traffic and fourfold-space requirements passed
together only at 524,288. The smaller banks expose the
fixed dictionary overhead. Hybrid needed up to 111,480,970
bytes on the largest bank to keep both indexes.

The largest Pair search averaged 253 pair lookups, 45.6
nonempty. It read 43.8 row pointers, 757.8 column entries,
91.2 list pointers, 512 postings and 3,785 saved IDs.
That totals about 11,674 logical address bytes per query
with a source and 11,659 without. Maximum posting visits
were 608 and rescoring read at most 4,864 IDs. These counts
exclude shared table reads, local scratch, arithmetic and
memory system effects. They establish no latency result.

Each pair table has 10,001 four-byte row pointers. Each
observed pair costs a two-byte column and a four-byte
offset, plus one final offset. Each posting costs four
bytes. Saved tags cost 16 bytes per record. The 90,000
shared bytes for letter flags and weights and the original
messages are separate. Build emits up to 28 postings per
record, sorted once. At full size the temporary dense
pair codes take 58,720,256 bytes and a 64-bit permutation
117,440,512 bytes, plus sorting and compression buffers.
No claim about peak memory or online construction.

For query length fixed at 32 and vocabulary fixed at
10,000, pair lookup and ordering are bounded independently
of bank size. The posting cap grows as the ceiling of
log₂ N. A dictionary deduplicates only visited slots and
the selector partitions reached scores, with eight tags
per address. Query memory uses a reusable 524,288-byte
weight vector plus space for the observed pairs and
bounded candidates. Scaling the query itself changes
the cost. Enumerating pairs is quadratic in the number
of distinct query tags.

## Reproduction

With F257, F471 and F479 archives and a fresh output path,
run `make test preflight` from this directory. Inspect
the setup evidence, then run `make run verify`. See the
[Makefile](Makefile) and [local files](/home/user/data/research/llm-fundamentals/exp_00481/001_pairpost/).
Both banks retain separate packed and query files at
every size. The preflight reproduced all 36,864 Full,
Rescore32 and Rescore128 decisions, plus empty, one-tag,
tie, partial list and changed-input cases. Fresh replay
rebuilt the packed arrays and all rankings. A separate
CPU audit checked every edge, reconstructed successful
and missing binary probe depths, re-ranked every query
and verified pairing, intervals and gates. No training,
closed exam or downstream reader.

Next, test whether these shortlists help predict future
subwords under the same full and missing conditions.
Repeat on a separate bank before using pair lookup as
a default. Keep a single-tag option for smaller banks
where it can still find the right source.
