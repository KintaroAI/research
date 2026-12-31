# F460 · Close part of a page while arrivals continue

[Plan](../tasks/00448-subword-pageclose.md)
· [Gates](../tasks/00448-subword-pageclose.json)
· [Stories](../dev/pageclose_panel.py)
· [Index](../dev/pageclose_index.py)
· [Study](../dev/subword_pageclose.py)
· [Scoring](../dev/pageclose_probe.py)
· [Tests](../dev/test_subword_pageclose.py)
· [Independent CPU check](../dev/audit460.py)
· Sources `dee99754`, `d17bf286` and `5e4ada72` · `exp/00460`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00460/001_pageclose/verified.json)

**Closing half a page nearly doubled correct selections
there, from 39 to 75 of 238.** However, the forecast
gain on those stories was uncertain and earlier stories
lost ground. Across all stories the measured change was
only +.000018 bits per next subword.

**At full size, Cap reproduced the eager index exactly
with 29.8% fewer construction projections.** It kept
93.17% of Static's forecast savings, below the required
95%. Total search and maintenance stay within O(N log N)
with a fixed upper limit on the content builds.

## What changed when the newest eight chunks closed?

At 56 chunks, change only the layout of the last 3,072
records. Half groups these together. Pages leaves them
in eight groups of 384. Keep every older record in its
original location. Use the same question, search budget
and scoring rule. First count how often the true source is
among 192 records reached, then two finalists and finally
the reader's choice. Positive savings measure the decrease
in bits per predicted subword compared with Recent, which
sees only the latest 96.

| Source group | Stories | Index | Reached | Finalist | Chosen | Savings |
|---|---:|---|---:|---:|---:|---:|
| Newest eight | 238 | Pages | 69 | 41 | 39 | .021258 |
| Newest eight | 238 | Half | 138 | 79 | 75 | .028636 |
| Earlier | 1,454 | Pages | 911 | 550 | 519 | .034286 |
| Earlier | 1,454 | Half | 899 | 538 | 508 | .033099 |

The reorganized group gained 46 finalists and lost
eight. Earlier stories gained two and lost 14. The beam
is shared, so the new layout can displace older records
even when their own summaries stay the same.

| Half minus Pages | Change in finalist rate, points | Change in savings |
|---|---:|---:|
| Newest eight | +15.97 [+10.50, +21.85] | +.007378 [−.001894, +.017341] |
| Earlier | −.83 [−1.38, −.28] | −.001187 [−.002869, −.000014] |
| All 1,692 | +1.54 [+.53, +2.54] | +.000018 [−.001912, +.001782] |

**Local effect inconclusive.** Finalist coverage gained
more than five points on the affected stories and stayed
within two points on the earlier ones. Both passed their
lower bounds of zero and −5 points respectively. The
forecast interval for the affected stories crosses zero.
On paired questions with the source missing, Half saved
+.001738 [+.000659, +.002973] over Recent and +.000183
[−.000406, +.000827] over Pages. Both lower bounds cleared
−.001. The earlier group was six times larger. Its losses
cancelled nearly all of the local gain in the overall mean.

## Does a fixed cap transfer to other stories?

At 64 chunks, compare Cap and Static across 1,920 paired
stories. The recent context alone cost 2.555944 bits per
predicted subword. Supplying the true record directly
cost 2.433925. Static saved .034138 [+.029799, +.038545]
over Recent, clearing .010 with a positive lower bound.
The 93.17% retention figure compares two deployed searches.
Cap recovered only 26% of the much larger saving from
being handed the true record.

| Cap comparison | Estimate and paired 95% interval |
|---|---:|
| Present vs Recent | +.031808 [+.027832, +.035774] |
| Present vs Static | −.002331 [−.004835, +.000024] |
| Savings less 95% of Static | −.000624 [−.003025, +.001689] |
| Savings less 90% of Static | +.001083 [−.001248, +.003310] |
| Finalist rate vs Static, points | −2.08 [−3.54, −.62] |
| Missing vs Recent | +.001759 [+.000799, +.002819] |
| Missing vs Static | −.000582 [−.001317, +.000165] |

**Transfer negative.** Cap missed the 95% mean requirement
and fell 40 finalists behind Static. At most 38 could be
lost to stay within two points. It cleared the −5 point
lower limit for coverage and the cost gates. The lower
limits for 90% retention and missing savings relative to
Static missed zero and −.001 respectively. The intervals
still allow a smaller difference in predictive value.

On the 623 stories whose observations and targets were
both beyond the earlier windows, Cap chose 184 correct
sources against Static's 189. They saved .025900 and
.026590 respectively, a descriptive 97.41% retention.
This subgroup has no separate success gate.

Intervals use 5,000 paired bootstrap draws of whole
stories with the 2.5 and 97.5 percentiles. Each draw keeps
both banks and all methods together. Use seed 4600 plus
the number of chunks, and seeds 4657 and 4658 for the
affected and earlier groups at 56 chunks.

## Four snapshots

All stories with the source present by each stop count,
with a second question in the opposite bank where the
source is missing. The paired counts at 52, 56, 60 and 64
are 1,587, 1,692, 1,808 and 1,920. A shared row means
both methods returned identical layouts, prices and
per-subword forecasts. The + / − columns count individual
finalists gained and lost against Pages at the same stop.

| Chunks | Index | Reached / finalist / chosen | Finalists + / − | Present savings | Missing savings |
|---:|---|---:|---:|---:|---:|
| 52 | Pages, Half | 966 / 585 / 553 | +0 / −0 | 0.034146 | 0.001792 |
| 52 | Cap | 954 / 581 / 546 | +51 / −55 | 0.034064 | 0.001927 |
| 52 | Catch | 977 / 591 / 553 | +73 / −67 | 0.033456 | 0.001958 |
| 56 | Pages | 980 / 591 / 558 | +0 / −0 | 0.032453 | 0.001555 |
| 56 | Half | 1037 / 617 / 583 | +48 / −22 | 0.032471 | 0.001738 |
| 56 | Cap, Catch | 1029 / 612 / 573 | +92 / −71 | 0.033046 | 0.001733 |
| 60 | Pages | 991 / 599 / 566 | +0 / −0 | 0.030582 | 0.001468 |
| 60 | Half | 1049 / 625 / 590 | +47 / −21 | 0.031121 | 0.001755 |
| 60 | Cap | 1043 / 623 / 583 | +94 / −70 | 0.031731 | 0.001730 |
| 60 | Catch | 1067 / 634 / 590 | +113 / −78 | 0.031918 | 0.001885 |
| 64 | Pages, Half | 1122 / 665 / 626 | +0 / −0 | 0.030473 | 0.002183 |
| 64 | Cap, Catch | 1179 / 692 / 653 | +137 / −110 | 0.031808 | 0.001759 |
| 64 | Static | 1250 / 732 / 689 | +147 / −80 | 0.034138 | 0.002341 |

### Did fresh records get a chance?

Slots measure the mean number of the 192 record comparisons
spent on the last four chunks. Empty gives the percentage
of queries visiting none of those records. Both include
queries from each bank. Other columns refer to stories
whose source is in those last four chunks.

| Chunks | Index | Slots | Empty | Stories | Reached / finalist / chosen | Finalists + / − | Present savings |
|---:|---|---:|---:|---:|---:|---:|---:|
| 52 | Pages, Half | 7.24 | 17.45% | 133 | 42 / 25 / 24 | +0 / −0 | 0.021124 |
| 52 | Cap | 6.92 | 19.12% | 133 | 41 / 25 / 25 | +1 / −1 | 0.017140 |
| 52 | Catch | 11.52 | 4.69% | 133 | 71 / 46 / 44 | +27 / −6 | 0.022341 |
| 56 | Pages | 6.15 | 24.38% | 105 | 30 / 18 / 17 | +0 / −0 | 0.021680 |
| 56 | Half | 12.36 | 0.30% | 105 | 61 / 31 / 30 | +17 / −4 | 0.033531 |
| 56 | Cap, Catch | 11.79 | 0.38% | 105 | 59 / 30 / 29 | +17 / −5 | 0.034242 |
| 60 | Pages | 6.26 | 25.28% | 116 | 27 / 18 / 17 | +0 / −0 | 0.013533 |
| 60 | Half | 5.72 | 28.48% | 116 | 25 / 17 / 16 | +0 / −1 | 0.012861 |
| 60 | Cap | 5.40 | 30.59% | 116 | 24 / 17 / 16 | +0 / −1 | 0.012515 |
| 60 | Catch | 9.40 | 9.98% | 116 | 57 / 34 / 30 | +21 / −5 | 0.016515 |
| 64 | Pages, Half | 12.19 | 0.00% | 112 | 68 / 42 / 37 | +0 / −0 | 0.029805 |
| 64 | Cap, Catch | 12.10 | 0.00% | 112 | 79 / 43 / 39 | +8 / −7 | 0.029851 |
| 64 | Static | 12.31 | 0.00% | 112 | 76 / 46 / 42 | +6 / −2 | 0.033936 |

When the last four chunks were still outside Cap's
smallest intermediate group at 60, empty queries rose
to 30.59%. Catch grouped those four too. It cut that
rate to 9.98% and selected 30 true records instead of
16. Mean savings across all stories changed by just
.000188. A boundary can matter a great deal for fresh
records and much less for the average prediction.

We can also follow the **same 133 sources** first seen
at 52 as more records arrive. The table gives finalists
and chosen counts. Changes between columns also involve
new distractors. Within a column the data stay fixed.

| Index | 52 | 56 | 60 | 64 |
|---|---:|---:|---:|---:|
| Pages | 25 / 24 | 23 / 22 | 23 / 22 | 47 / 42 |
| Half | 25 / 24 | 48 / 45 | 46 / 43 | 47 / 42 |
| Cap | 25 / 25 | 44 / 41 | 43 / 40 | 45 / 41 |
| Catch | 46 / 44 | 44 / 41 | 43 / 40 | 45 / 41 |

## Question and controls

In [F455](../00455-subword-runfair/README.md) ranking by
content inside fixed-size pages retained 92.24% of a
static index's savings when every page was full. At a
different point in the stream with a half-filled page,
27% of queries visited none of the newest four chunks.
The stories also differed between those measurements.
Here we can close just the first half of that page
while holding the stream and questions fixed.

Records arrive one at a time. Each stores 128 exact
subwords and one frozen key from the sum of the two
64-subword F370 unit keys. Keep the original append
address. Each chunk holds 384 records. Closing a group
means sorting addresses by repeated balanced content
splits within the entire group. Larger parents can link
these trees in chronological order without resorting.

| Method | Content builds, in chunks | Largest range here |
|---|---|---:|
| Pages | 1 and 16 | 6,144 |
| Half | 1, 8 and 16 | 6,144 |
| Cap | 1, 8, 16 and 32 | 12,288 |
| Catch | Every doubling until the final two halves | 12,288 |
| Static | One content build across the entire bank | 24,576 |

At 52 chunks, Pages and Half both leave four individual
chunks at the end. At 56, Half groups all eight. At 60,
that group remains below the threshold for a full page,
with four new chunks following it. At 64, both schedules
build the identical complete page. Cap additionally
rebuilds the oldest 32 chunks and, at 64, the newer 32.
Catch also groups the last four chunks at 52 and 60.
It must agree with Cap at 56 and 64.

Search keeps one beam of up to 64 branches across all
ranges. It scores 192 individual records and prices two
using only the observed 96 subwords. Archive routes and
prices before scoring the next 32. The retrieved view
of the frozen F258 reader begins with a weight of 75%
if accepted and 6.25% otherwise. Give the rest to Recent.
Update these mixture weights as actual answers arrive.
No model training or new calibration.

## Different open stories and previously unused endings

Use the same 27,008 open documents as [F386](../00386-subword-confirm/README.md).
Their canonical document hashes are disjoint from the
[F376](../00376-subword-width/README.md) documents used by
F451 and F455. Earlier experiments used other windows of
these stories. Take the last 352 subwords of each eligible
story. Store the first 128, hide 96, observe the next 96
and predict the final 32. All 32 targets lie beyond the
entire original F386 window. For **623 of 1,920** even
the observations lie wholly beyond it. Some older source
or observed words can still overlap earlier open work.

Length and position screening retained 125 pilot stories
and 1,001 and 984 potential stories in the two source groups.
There were no paragraph-break, duplication or exact training
exclusions in that set. Check each stored half, observed
words, observed words plus targets, and all 32 targets
against the F257 training sequence. Take the first 96
eligible pilot cases and the first 960 from each measured
group in the original randomized order. Keep F386's
addresses and distractor documents. Unselected stories
provide their original gap-32 records.

Each question has an earlier source in one bank and a
missing control in the other. Search both banks at every
stop. Select paired stories only after confirming the
source has arrived. These checkpoints overlap. The results
concern story endings in a randomized stream, with no
closed exam access.

## Cost of keeping a growing index

Counts are per bank across the 64 appends of 384
records. Each content split uses seven projections per
input row and six sorting passes. Sorted and remapped
count entries, including repeat visits. Summaries count
writes inside content builds. Bridges count other node
updates. The last column charges every projected row
in the busiest append of 384.

| Index | Projections | Sorted | Remapped | Summaries | Bridges | Worst projections |
|---|---:|---:|---:|---:|---:|---:|
| Pages | 3,096,576 | 2,654,208 | 49,152 | 32,700 | 317 | 491,904 |
| Half | 4,816,896 | 4,128,768 | 73,728 | 49,076 | 309 | 706,944 |
| Cap | 6,881,280 | 5,898,240 | 98,304 | 65,458 | 307 | 1,739,136 |
| Catch | 9,805,824 | 8,404,992 | 147,456 | 98,178 | 264 | 1,878,912 |
| Static | 2,236,416 | 1,916,928 | 24,576 | 16,383 | 0 | 2,236,416 |

Cap used 12.35% of the 55,716,864 projections of F451's
reset at every flush and 70.18% of Catch's. A single large
closure could still remap 21,888 entries including repeated
work. The largest group rebuilt had 12,288 records.

On one AMD EPYC 7702P thread, measure the three method
orders in each bank after warmup. Build time includes
initialization and all 64 chunks, or a single build for
Static. Report medians with minima and maxima for total
time. Worst is the median length of the slowest flush
per trial. The last four columns time 256 queries at each
prefix. Exclude key extraction, validation, storage,
pricing and the reader.

| Index | Build seconds [min, max] | Worst ms | 52 ms | 56 ms | 60 ms | 64 ms |
|---|---:|---:|---:|---:|---:|---:|
| Pages | 1.803 [1.755, 1.864] | 264.6 | 85.2 | 87.1 | 87.9 | 89.1 |
| Half | 2.634 [2.594, 2.666] | 371.8 | 85.9 | 87.1 | 88.0 | 88.8 |
| Cap | 3.890 [3.772, 3.957] | 990.4 | 85.8 | 87.0 | 87.8 | 88.8 |
| Catch | 5.374 [5.250, 5.476] | 1053.6 | 85.6 | 87.1 | 87.9 | 89.1 |
| Static | 1.592 [1.406, 1.964] | 1592.3 | — | — | — | 88.4 |

Cap's median build took 27.6% less time than Catch's.
The worst flush still approached one second on this
implementation. A static build is cheaper when all
records are available upfront. Timings are descriptive
on a shared machine.

## Scaling and actual scoring work

A frozen maximum range means each record enters at most
four content builds in Cap, independent of the total bank
size. The chronological bridges between ranges need at
most logarithmic work per completed chunk. With fixed
key width, beam width and record length, Cap, Half and
Pages all stay within **O(N log N) total** for N appends
and N searches. A query follows at most 128 child scores
per depth, then 192 records, plus at most 383 unfinished
records away from a chunk boundary.

Catch has no fixed range cap. Regrouping every doubling
costs O(N log² N) projections and up to O(N log³ N)
comparisons with comparison-based sorts. The one-time
Static reference needs O(N log N) projections and up
to O(N log² N) comparisons. Operation counts do not
establish retention at larger scales.

| Chunks | Records per bank | Paired stories | Dots per query | Dots per method including copies |
|---:|---:|---:|---:|---:|
| 52 | 19,968 | 1,587 | 1,170 | 4,792,320 |
| 56 | 21,504 | 1,692 | 1,184 | 4,849,664 |
| 60 | 23,040 | 1,808 | 1,200 | 4,915,200 |
| 64 | 24,576 | 1,920 | 1,214 | 4,972,544 |

Charge all 4,096 scored queries across both banks, including
256 padding copies and real cases in which the source
has yet to arrive. Each method uses 1,302 logical reader
positions per query, or 5,332,992 at each tested stop.
Only the final snapshot includes Static.

All methods reserve [F451's index arrays](../00451-subword-runs/README.md#scaling-and-space)
at capacity, 16,889,671 bytes per bank including 14,407
bytes of counters, offsets and aggregate sums. Holding
a normalized 12,288-record range for sorting uses another
12 MiB, with a second matrix of the same size for gathering
and 4 MiB for sums during aggregation. These are principal
temporary arrays. Sort workspaces and allocator overhead
can add to peak use. No full export is needed for a live
query.

## Verification and reproduction

In qualification, Cap reproduced F455 Catch at 56 and 64
chunks in both original banks. Half reproduced F455 Pages
at 64. This included identical layouts, finalists, prices
and forecasts. On 96 **separate ending** pilot stories
a supplied record cost 2.417220 bits against 2.529621
for recent text and 2.654560 for a rotated record.
Both savings cleared .02. Changing hidden subwords
preserved the visible input. Damaging later answers
left the first predicted cost unchanged.

Synthetic openings included partially filled chunks, exact
full rankings, and the records before and after closure.
Fresh replay reverses query order, changes the copied rows,
and checks every retained output. The independent CPU audit
recovers the original windows, checks corpus overlap with
another filter, reconstructs layouts, query rankings,
prices, mixture scores, work counts, intervals and decisions.

Use [the Makefile](Makefile) with a new `OUT` directory,
F455 and its verified dependencies in `DATA`, the original
TinyStories data47 and data48 files and an RTX 4090.
Run `make test preflight`, check gates, then
`make run verify`.

The [first attempt](/home/user/data/research/llm-fundamentals/exp_00460/aborted/run.log)
stopped while checking the first bank's layouts, before
pricing the new questions or forecasting their answers.
A check incorrectly expected identical Cap and Catch
orders at 60 chunks. Their last four chunks intentionally
differ. Of 23,040 addresses, 1,535 differed inside that
1,536-record suffix. We made the layout and forecast
checks use the registered boundary rules, required equal
earlier addresses and added a regression test. The
requalified input archive was byte-identical. No change
to arms, data, thresholds or decisions.

The [second attempt](/home/user/data/research/llm-fundamentals/exp_00460/aborted2/run.log)
completed both banks. It stopped before compiling the
first results table because the field names passed between
prediction and scoring had an extra dash. We corrected
the names, added a synthetic end-to-end test at all four
boundaries and repeated qualification. Before scoring,
the new run required a byte match to all 49 files
from that attempt, including every price, forecast,
record, source key and maintenance ledger. The commands
below reproduce the comparison fingerprint from either
run's output directory.

```bash
export LC_ALL=C
sha256sum b*.npz endings.npz | sha256sum
# 9d9b6a93cab9411d57d8a3e8b252ad4493f77f6f726b39a48ce6d5a03b01ecf4
```

The hash covers numerical arrays and their saved bytes. It
excludes elapsed times and machine logs. The original
stack used Python 3.12.3, NumPy 2.4.2, PyTorch 2.10.0
with CUDA 12.8 and driver 595.99.02. A backend or
serialization change can fail this strict test. Fresh
replay checks the original timing file's digest and
statistics. Timing itself can vary with load.

## Next test

At full size Cap failed to reach 741 of 1,920 sources.
Of the 1,179 it reached, 487 then missed the two finalist
slots and another 39 lost during pricing. Distinguish
losses along the tree from problems with the final ranking.

Keep the full Cap layout and move search slots between
depths without changing total dot products. At depths
7 through 12, try survivor counts of 80, 80, 80, 48,
48, 48 and the reverse, against a flat 64. All three
retain 384 intermediate survivors and end with 64 triples.
Track where each true path disappears, then predict with
the same reader. Repeat on the earlier F455 panel and
include an unfinished page. This proposal tests a
different question from [F376](../00376-subword-width/README.md),
which changed the overall budget.
