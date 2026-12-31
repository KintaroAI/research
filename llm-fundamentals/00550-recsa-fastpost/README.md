# F550 · Faster lookup preserved the retrieved passages

[Plan](../tasks/00538-recsa-fastpost.md) · [Checks](../tasks/00538-recsa-fastpost.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00550/001_fastpost/verified.json)
· [Timings](/home/user/data/research/llm-fundamentals/exp_00550/001_fastpost/timings.json)
· [Index](../dev/recsa_fastpost.cpp) · [Runner](../dev/recsa_fastpost.py)
· [Timing](../dev/recsa_fastpost_time.py) · [CPU replay](../dev/audit550.py)
· Source `dc53aa98` · `exp/00550`

**All exactness, speed and allocation checks passed.** Compiling
the existing RareKeys lookup cut the full Shared reader's time by
**89.55% on F478** and **89.43% on F542**. It returned exactly the
same ranked passages on all 12,288 lookups. Final posting storage
fell from about 62.8 MiB to 24.8 MiB per bank. Including shared text
and keys raises those figures to 86.8 and 48.8 MiB.

This is a speedup over the Python implementation at a fixed search
budget. Even after the change, using memory with Shared took just
over **nine times** as long as forecasting from recent text alone.

## Which work stayed the same?

Reuse two open sets of 3,072 stories. On each set every question goes
to two banks of 49,152 passages. The first 128 subwords of the story
are available in one bank, absent from the other. After a gap of 96,
the model sees 96 subwords and forecasts the next 32, seeing each
true subword after scoring. The time to search is supplied.

RareKeys collects the subwords containing a letter and adjacent pairs
with a letter in either piece. Select up to 16 distinct clues by lowest
positive document frequency. Visit up to the first 16 records for each
clue. Fill any shortfall below 16 candidates from the earliest unused
addresses. Rank each reached record by the sum of inverse frequency
weights for **all** matching distinct clues. Smaller addresses break ties.
Take the lexical winner and the strongest folded key among the next 15.

The compiled index keeps a table of 32-bit term IDs, frequencies and
linked posting lists in contiguous arrays. It reads the 128 original
subwords again on every candidate. Neither implementation saves
record-specific term sets or query results. When the index grows,
we compute the same binary64 weights as Python for counts 1 through
the new bank size. With this size cap, every positive weight is
greater than 2⁻¹⁶. Scaling by 2⁶⁸ makes the binary64 terms integral.
Accumulate them exactly in 128 bits and round once to binary64.

Across 12,288 lookups, both implementations visited 1,952,695
posting links. They scored 1,755,562 candidate records, including
nine fallback addresses. Both inspected 304,732,672 distinct clues
within those candidate records, counting repeated reads. Candidate
order, binary64 scores and all seven work counts agreed exactly.

## Effect on reading

[F546](../00546-recsa-sharedprice/README.md) evaluated these readers
on [F478](../00478-subword-lexbank/README.md)'s questions.
[F549](../00549-recsa-repeatread/README.md) repeated them on
[F542](../00542-recsa-calibration/README.md)'s separate questions.
The savings below are from those full studies, in bits per predicted
subword over Recent, giving equal weight to present and missing
sources. This study preserves the forecast inputs. It does not train
or improve the readers.

| Reader | F258 positions | Vocabulary projections | F478 saved | F542 saved |
|---|---:|---:|---:|---:|
| Recent | 127 | 32 | 0 | 0 |
| Three | 1,367 | 352 | .021398 | .020326 |
| Shared | 637 | 352 | .021883 | .020858 |
| Pointer | 127 | 32 | .014728 | .011913 |

Recent sees the prompt alone. Three and Shared mix that forecast
with two passage-conditioned ones. Three checks the fit of each
passage to the prompt in separate passes. Shared reuses the states
built for forecasting. Pointer uses Recent and a separate learned
copy head over both passages. Its counts exclude the copy head.
The same weaknesses remain. Shared still cost more than Recent on
2,046 and 2,058 of 3,072 source-missing questions respectively.

## Live time for 128 questions

Use 64 sampled questions per bank, seeded 5461 on F478 and 5501 on
F542. The F478 sample is exactly F546's. Search includes live F370
query encoding, lookup, folded reranking, gathering and cosine
calculation. Reader time includes all downstream forecasting and
scoring. Synchronize across CPU and GPU boundaries. Exclude index
construction, model loading and compilation.

All paths ran once to warm up and six times in rotating order.
The table gives medians in milliseconds and ranges for totals.
Ratios are medians of paired times against Python Shared on the same
questions, except that both Pointer rows compare against Python Pointer.
Wins count rounds with a lower total. Recent pays zero for search.

| Panel | Path | Search | Reader | Total [range] | Search ratio | Total ratio | Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| F478 | Recent | 0.0 | 14.5 | 14.5 [14.4, 14.7] | 0.0000 | 0.0112 | 6 |
| F478 | Python Shared | 1227.6 | 66.7 | 1294.3 [1293.2, 1299.8] | 1.0000 | 1.0000 | 0 |
| F478 | Native Shared | 69.7 | 65.2 | 135.3 [134.4, 135.7] | 0.0568 | 0.1045 | 6 |
| F478 | Python Pointer | 1229.5 | 20.4 | 1249.9 [1232.7, 1255.5] | 1.0000 | 1.0000 | 0 |
| F478 | Native Pointer | 69.7 | 19.1 | 88.9 [88.1, 89.7] | 0.0568 | 0.0712 | 6 |
| F478 | Native Three | 69.0 | 135.3 | 204.4 [203.1, 207.0] | 0.0562 | 0.1580 | 6 |
| F542 | Recent | 0.0 | 14.5 | 14.5 [14.4, 15.0] | 0.0000 | 0.0115 | 6 |
| F542 | Python Shared | 1198.5 | 66.9 | 1264.7 [1258.0, 1282.8] | 1.0000 | 1.0000 | 0 |
| F542 | Native Shared | 68.3 | 65.2 | 133.3 [133.1, 138.1] | 0.0571 | 0.1057 | 6 |
| F542 | Python Pointer | 1196.4 | 20.2 | 1216.9 [1210.0, 1223.1] | 1.0000 | 1.0000 | 0 |
| F542 | Native Pointer | 68.3 | 19.0 | 87.3 [86.7, 89.1] | 0.0571 | 0.0718 | 6 |
| F542 | Native Three | 67.2 | 135.6 | 203.0 [201.1, 204.6] | 0.0561 | 0.1603 | 6 |

Native Shared had to stay below or equal to one quarter of Python
Shared's search time and half its total time, beating the latter
in at least five rounds on each set. Search time fell **94.32%**
and **94.29%**. Total time fell in all six rounds on both sets.
Search and downstream reading now take similar time with Shared.

With the compiled search, Shared took 66.2% and 66.0% of Three's
total time. It took 1.52 and 1.53 times as long as Pointer. In F546
the Python index left Shared only 1.039 times as expensive as
Pointer on F478, at 1,297.0 versus 1,246.3 ms. The corresponding
Three time was 1,364.9 ms. Those historical values give context.
The ratios for this decision use the paired timings above.

The reader runs in blocks of 32. F370 pads the 64 questions in each
bank to its usual 512-row encoder batch. These measurements describe
batched prediction of known targets. Single-token generation and
search triggers in uninterrupted text were outside the test.

## Construction and allocation

Times are milliseconds per bank, each measured once. The last
digit in the bank label is its index, 0 or 1. Cold starts
from an empty index and writes all 49,152 passages at once.
Growth starts empty and writes batches of 24,576, 12,288 and 12,288.
Both include frequency and scoring table setup. Frozen F370 key
construction from the two halves is shared and timed separately.
Measurements start with available token IDs. The first F370
measurement includes the first call on this process.

| Bank | Python cold | Python batches | Sum | Native cold | Native batches | Sum | F370 keys |
|---|---:|---|---:|---:|---|---:|---:|
| 4780 | 6011.6 | 2889.3 / 1807.7 / 1446.1 | 6143.0 | 189.5 | 94.6 / 57.4 / 51.5 | 203.5 | 421.4 |
| 4781 | 6082.9 | 3364.1 / 1606.1 / 1543.5 | 6513.7 | 192.0 | 108.4 / 67.1 / 61.1 | 236.7 | 268.0 |
| 5420 | 5783.7 | 3307.3 / 1512.3 / 2180.7 | 7000.4 | 183.0 | 101.6 / 53.5 / 50.8 | 205.9 | 263.0 |
| 5421 | 5231.5 | 3350.3 / 1532.1 / 1522.1 | 6404.5 | 190.9 | 103.5 / 60.9 / 57.9 | 222.3 | 269.6 |

Sizes in MiB include the posting index and document frequencies.
Final native storage had to stay at or below Python for every
cold and incremental build. All eight comparisons passed.
The count of distinct clues and stored record links refers to the
final bank. Slashes separate successive bank sizes. Add **12 MiB**
for the original records and **12 MiB** for the folded keys per
full bank in either implementation.

| Bank | Clues | Links | Python cold | Python growing | Native cold | Native growing |
|---|---:|---:|---:|---|---:|---|
| 4780 | 332,074 | 1,346,516 | 62.776 | 49.302 / 56.614 / 62.776 | 24.760 | 16.385 / 24.760 / 24.760 |
| 4781 | 332,349 | 1,347,280 | 62.801 | 49.349 / 56.656 / 62.801 | 24.760 | 16.385 / 24.760 / 24.760 |
| 5420 | 331,391 | 1,347,384 | 62.749 | 49.328 / 56.613 / 62.749 | 24.760 | 16.385 / 24.760 / 24.760 |
| 5421 | 331,331 | 1,347,609 | 62.747 | 49.347 / 56.646 / 62.747 | 24.760 | 16.385 / 24.760 / 24.760 |

The [accounting](../dev/recsa_fastpost_index.py) charges Python
dictionaries, lists and unique integer objects by identity. Native
figures include the table, links and scoring weights at allocated
capacity. Both include wrapper objects and letter flags. These are
container sizes, excluding allocator overhead, process memory,
temporary arrays, compiler and model weights.

This implementation rebuilds the all-count weight table on each
batch insert. Appending one item at a time would cost work linear
in current bank size per update just for that table. The growth
test covers three batches. No speed or complexity claim extends to
a token-by-token stream or larger banks.

## Verification and limits

Use the [Makefile](Makefile) with a fresh `OUT` and archived inputs
under `DATA`. Run `make test preflight`, check setup and admission,
then `make run verify`. The native module builds in a temporary
directory with g++ 13.3, C++17, -O3 and no fast math. Lookup is a
single CPU thread on an AMD EPYC 7702P. We used an RTX 4090 and
checked for exclusive compute access before and after each timing
round. All model weights stayed frozen. The closed exam stayed sealed.

Synthetic cases exercised ties, duplicates, absent clues, table
collisions, growth and a damaged posting. Preliminary checks
covered 32 actual queries per bank at each size and the final
forecast cost of each reader. The full run checked 64 queries per
bank at each size, all frequencies and stored addresses after cold
and incremental construction, and all 12,288 final lookups. It
recomputed the full ordered Python reference for F542. F478 had
retained that reference. Both sets matched the archived top 16,
final pairs and model inputs. Every timed 32-subword forecast
matched its archived per-target costs within 2 × 10⁻¹¹ bits.
For the remaining forecasts the equivalence follows from identical
inputs and frozen readers.

A fresh process rebuilt the indexes and verified the raw outputs
and summary against saved timings. An independent CPU replay
reconstructed term sets, scores, posting visits, pair choices,
inputs, storage checks and timing decisions. It reused the measured
times. The development suites passed.

**Next** pair this index with the frozen Found reranker in
[F551](../00551-recsa-finalists/README.md) and
[F553](../00553-recsa-streamrank/README.md). Measure its cost
against cosine with all feature computation included. Compare storing
the half keys with encoding just the 16 finalists on demand.
