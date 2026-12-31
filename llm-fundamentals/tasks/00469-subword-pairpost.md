# F481 · Intersections before search

[F479](../00479-subword-budgetpost/README.md) recovered 107
of Full's 221 individual source hits at 524,288 records when
limited to 608 posting visits. A wider search retained 202
at four times the cap. Spend more address space at write time
to retrieve two matching tags in a single list. Can this
recover Full's hits at the original posting budget?

## Fixed open banks

Reuse both F479 banks with all 1,536 F471 questions in each,
including their source-absent controls. Keep all original tags,
orders, scores and tie rules. Confirm at 1,024, 8,192, 65,536
and 524,288 records. Compare against Full, Rescore32 and
Rescore128 on these identical banks. Recover all F479 Full
and Rescore32 decisions before admission. Hash-check the saved
archives and recheck bounded and unbounded F479 traversals.
No reader or model training and no closed exam.

## Two-word addresses

In increasing record order, index every unordered pair of
distinct non-padding tags among the eight stored IDs. At most
28 postings per record. Use a sparse packed index. Group by
the smaller ID with 32-bit pointers. Within each group store
the sorted larger IDs in 16 bits, their 32-bit offsets into
the posting table and the 32-bit slots in each list. Keep
the eight 16-bit tags for final scoring. Keep a singleton
index only when required. Count these bytes separately from
the shared table and temporary build storage. No per-query
allocation proportional to bank size.

Each query sees only F479's visible 32 subwords. Look up
all pairs among distinct letter-bearing query IDs. Count both
present and empty pair lookups. Search the sorted larger ID
columns by binary search. Charge actual row pointers, column
keys read, posting offsets, posting entries and saved tag
probes separately. Keep the fixed table accesses and arithmetic
distinct from index traffic. At most 496 pair probes per
query. Enumerating query pairs costs quadratically in the
number of query tags even when few are present in the index.

Compare three policies at a cap of 32 times ceiling log₂ N,
giving 608 posting slots at 524,288. Also show the sensitivity
of the primary at 8 and 128 times ceiling log₂ N.

* **Pair** is primary. Prefer the pair whose two fixed F471
  weights sum highest. Break ties by shorter list, then the
  two IDs in ascending lexicographic order.
* **ShortPair** visits shorter pair lists first, ties by
  the two IDs in ascending order.
* **Hybrid** reserves at most 75% of total visits for Pair.
  Spend the remainder, including unused pair visits, on
  F479's shortest single-tag lists first.

Read a whole list if budget permits. Otherwise take the
same evenly spaced midpoints as F479. Charge all visits
including duplicates. Rescore each unique reached record
using its eight tags, summing the fixed weights of shared
IDs in increasing ID order. Return eight slots in descending
score order with ties broken by smaller address. If short,
complete the list with unused low addresses at zero score.
Report source hits due to padding separately. Preserve
F479's exact top-eight hit convention. List selection may
use sorting over the bounded set of query pairs. Deduplication
and rescoring must not require a sort or scan of the archive.

## Outcomes

The main size is 524,288. Record the full scale curve, top
one, top eight, overlap with Full's entire list, sources touched,
sources with zero, one and multiple shared tags, individual
Full hits retained, lost and newly added. Report whether
each policy retains every Full hit. Measure posting visits,
tag probes and dictionary work for both support directions.

Register three separate decisions for Pair at the main size.

1. **Perfect recovery** requires retaining all 221 individual
   Full hits, regardless of promotions.
2. **Practical recovery** requires retaining at least 95% of
   Full's individual hits and netting at least 100% of its
   hit count. The lower bound of the paired retained fraction
   must exceed 90%. The lower bound of the paired net coverage
   gain versus 90% of Full and versus Rescore32 must each
   exceed zero. Require a positive point gain over Rescore32
   within each of the two banks.
3. **Cost** requires at most four times Rescore32's address
   bytes in each bank and mean address probes below half of
   Full's posting visits, separately with and without a source.
   Count row pointers, column reads, list offsets, visits and
   saved tag IDs in these address probes. Report index byte
   traffic separately as well. This guard does not compare
   total runtime or all instructions. Enforce the 608 visits
   and 4,864 saved-tag probes per query as hard constraints.

Use 5,000 paired whole-query resamples stratified by originating
bank, seed 4811. Report 2.5th and 97.5th percentiles. Point
failure is negative. Interval failure alone is inconclusive.
Read any secondary outcomes descriptively.

## Qualification and verification

Verify F471, F479 and the recovered full and limited lists.
Test the packed representation against a direct map including
empty and one-tag inputs, missing pairs, repeated words,
partial reads, padded records, ties and damaged query words.
Check exact address and budget arithmetic, support, decisions
and paired aggregation on synthetic data. Stop on a reference,
causality or budget violation. Save the packed arrays,
per-query indices and work separately for each bank and
size. Rebuild and replay, then audit decisions, lookup counts
and every final list with a separate CPU implementation.
Success here cannot establish next-token benefit. The reused
questions and banks are development evidence.
