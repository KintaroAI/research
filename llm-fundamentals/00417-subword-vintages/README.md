# F417 · A newer index can crowd every old target out of first place

**Saved keys failed. Full refresh passed.**
[Plan](../tasks/00405-subword-vintages.md) · [Checks](../tasks/00405-subword-vintages.json)
· [Extraction](../dev/subword_vintages.py) · [Ranking](../dev/vintage_probe.py)
· [Tests](../dev/test_subword_vintages.py) · [CPU audit](../dev/audit417.py)
· Source `47c064fb` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00417/001_vintages/verified.json)

**The reader could recover 1,942 of 2,048 original records if given
the address. In a bank mixing two writing dates, it found zero of
8,192 original targets first.** Rebuilding all search keys from the
saved roots restored 3,688 wins, almost the 3,698 available from
reindexing original text. The archived messages themselves never changed.

## Let older and newer records compete

[F354 Split](../00354-subword-relative/README.md) wrote 2,048 open
TinyStories passages of 64 subwords. After 12,288 training updates,
[F396 Practice](../00396-subword-stableforecast/README.md) wrote the
same passages again. Call these the original and intermediate dates.
After another 12,288 updates, [F411 Pair](../00411-subword-pairpractice/README.md)
had practiced reading both formats on current examples. Compare
[F403 First and Latest](../00403-subword-generations/README.md), who
practiced just one apiece, on the same schedule. Freeze all weights.

Each 16-subword quarter asks for its own full passage, giving 8,192
literal quotes across two banks of 1,024 records. A query sees only its
16 IDs. For each bank, let 512 even slots use original records and 512
odd slots use intermediate ones. Swap the dates and rerun. Each quote
has one target at each date across these two assignments, with all
the same competing passages. This is the preplanned mixed-bank
diagnostic. The two assignments use the same queries.

* **Saved** keeps each record's search key from the writer at its date.
* **Refresh** passes only its 1,024-byte root through the latest
  decoder, then recomputes the search key from whatever IDs it produced.
* **Fresh** uses the actual text to write all keys and roots again.

| Pair, mixed bank | First / 8,192 | First | Top ten | Found and read all 64 | Intermediate winners / 8,192 |
|---|---:|---:|---:|---:|---:|
| Saved, original target | 0 | 0% | 1.27% | 0% | 8,192 |
| Saved, intermediate target | 3,711 | 45.30% | 80.41% | 42.65% | 8,191 |
| Refresh, original target | 3,688 | 45.02% | 77.86% | 42.70% | 2,271 |
| Refresh, intermediate target | 3,694 | 45.09% | 77.88% | 42.50% | 5,924 |

With Saved keys, an intermediate record won **16,383 of 16,384**
searches. Most of those wins were wrong. Even excluding ambiguous
quotations left zero original wins out of 8,113. Both other readers
also got zero original targets first in the mixed bank. After refresh,
intermediate records won 8,195 times for Pair. No first-place ties
occurred in any scan.

## Separate the dates to isolate search drift

Each condition now contains 1,024 records from a single writer in
each bank. As in [F406](../00406-subword-keydrift/README.md), rank
every record by FP64 cosine against the current query. A record key
averages four FP16 projections of 128 coordinates in FP64. Each
quotation is literally one of the four inputs to that average.
Fresh and historical references use their own roots. Saved and
Refresh always use the corresponding old roots. Kept counts how many
of the original 2,032 or intermediate 3,237 historical wins still win.

| Reader, keys and date | First / 8,192 | First | Top ten | Found and read all 64 | Kept |
|---|---:|---:|---:|---:|---:|
| Split, original | 2,032 | 24.80% | 57.09% | 22.47% | 2,032 |
| Practice, Saved original | 949 | 11.58% | 38.27% | 10.78% | 633 |
| Practice, Refresh original | 3,226 | 39.38% | 73.93% | 36.85% | 1,554 |
| Practice, intermediate | 3,237 | 39.51% | 74.00% | 36.65% | 3,237 |
| Pair, Saved original | 880 | 10.74% | 35.78% | 10.24% | 577 |
| Pair, Saved intermediate | 3,030 | 36.99% | 72.42% | 34.90% | 2,614 |
| Pair, Refresh original | 3,687 | 45.01% | 77.86% | 42.69% | 1,609 |
| Pair, Refresh intermediate | 3,694 | 45.09% | 77.88% | 42.50% | 2,915 |
| Pair, Fresh | 3,698 | 45.14% | 77.98% | 42.75% | 1,615 / 2,924 |

Thus the original index was already weak in isolation. Mixing in
intermediate keys took away another 10.74 percentage points
[9.88, 11.65] on original targets. It raised intermediate-target
success by 8.31 points [7.71, 8.92]. The different key sets compete
on one numerical scale. This experiment cannot tell whether simple
score calibration would fix that imbalance. Refresh also changes
the within-date ordering.

## Registered comparisons

Pair's differences in top-one retrieval are in percentage points.
Use 5,000 paired percentile draws of records within each fixed bank,
keeping a record's four quotes together, seed 4171.

| Difference | Original, estimate [95%] | Intermediate, estimate [95%] |
|---|---:|---:|
| Saved minus historical | −14.06 [−15.10, −13.04] | −2.53 [−3.28, −1.75] |
| Saved minus Fresh | −34.40 [−35.66, −33.12] | −8.15 [−8.97, −7.35] |
| Refresh minus Saved | +34.27 [33.00, 35.50] | +8.11 [7.31, 8.91] |
| Refresh minus Fresh | −0.13 [−0.28, 0.01] | −0.05 [−0.21, 0.11] |
| Gain over 80% recovery | +6.75 [6.46, 7.02] | +1.58 [1.36, 1.80] |

Saved missed the five-point tolerance against Fresh for both dates.
It also missed the 20% floor and five-point historical tolerance for
original records. Refresh cleared the two-point tolerance and 80%
recovery requirement with both lower bounds. It recovered 99.61%
of the available retrieval gain on original records and 99.40% on
intermediate records. Despite that improvement, 423 of the original
2,032 wins were lost. The intervals condition on these checkpoints
and banks.

## Did the two-writer practice itself fix search?

| Reader | Reads original / intermediate, each of 2,048 | Saved first, original / intermediate | Refresh first, original / intermediate | Refresh joint, original / intermediate |
|---|---:|---:|---:|---:|
| First | 1,946 / 1,914 | 10.77% / 36.88% | 45.01% / 45.12% | 42.77% / 42.10% |
| Latest | 1,757 / 1,935 | 10.67% / 36.90% | 44.69% / 45.13% | 38.65% / 42.68% |
| Pair | 1,942 / 1,931 | 10.74% / 36.99% | 45.01% / 45.09% | 42.69% / 42.50% |

Pair's better original reads over Latest translated into a 4.04-point
[3.28, 4.82] gain in **joint** success after Refresh. The corresponding
search gain alone was 0.32 points [0.01, 0.62]. Against First, the
difference in joint success was −0.09 points [−0.51, 0.34] on original
records and +0.40 [−0.01, 0.81] on intermediate records. The two
writers have no clear joint advantage over keeping only the first.

| Pair, single date | First quarter | Second | Third | Fourth | Bank 1 | Bank 2 | Unique / 8,113 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved original | 7.81% | 13.96% | 13.92% | 7.28% | 10.72% | 10.77% | 879 |
| Saved intermediate | 28.03% | 45.65% | 47.51% | 26.76% | 36.65% | 37.33% | 3,022 |
| Refresh original | 33.50% | 56.45% | 56.35% | 33.74% | 45.00% | 45.02% | 3,681 |
| Refresh intermediate | 33.54% | 56.59% | 56.30% | 33.94% | 45.00% | 45.19% | 3,688 |
| Fresh | 33.59% | 56.69% | 56.49% | 33.79% | 44.97% | 45.31% | 3,692 |

## Costs and checks

Refresh requires one full decode and encode per stored record plus
writing replacement keys. A hypothetical FP16 stored mean takes
256 extra bytes per record. This test keeps the precise mean in FP64
and does full scans. Even perfect search would leave some old roots
unreadable. This one-domain, reused panel tests literal quotation
access over two changes. It cannot establish semantic memory,
end-to-end prediction benefit or how long a repair would last.

Use the F257, F354, F396, F403, F406 and F411 archives and the
[Makefile](Makefile) on a 3090. Four tests and all eight setup groups
passed. The five historical rankings matched F406 exactly, including
six wins after cycling the original keys. The setup checked isolated
quotes, altered neighbors, all five archived writers and both
orientations. The weakest old-read group had 1,757 complete reads
against a 1,700 minimum. Main extraction took 33.34 seconds and
ranking took 17.05 seconds under shared load. These are study costs.

Fresh-process replay matched all saved arrays and scores. A separate
CPU implementation checked 262,144 top-ten lists, dates, ties,
source reads, 30 intervals and decisions as a self-review. No model
updates or closed data were used in this study.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
