# F422 · Reopen a few records at both writing dates

[F417](../00417-subword-vintages/README.md) recovered older quotes
by decoding all roots and updating their search keys. A single date
bit and score adjustment in [F419](../00419-subword-datecal/README.md)
left an absolute ceiling of 15% on original targets even with the
correct date supplied. Can we leave the index unchanged and reopen
a few candidates on demand, as suggested by the reranking result in
[F410](../00410-subword-rerank/README.md)?

## One scan and a fixed allowance

Use Pair's same 8,192 literal 16-ID quotes, two 1,024-row banks
and both mixed-date assignments. Each passage appears once per
date across the two assignments. Keep the same 64-ID stored roots,
reads, old and refreshed projections, full FP64 cosine scans and
targets. No new learning. Simulate opening only selected roots
using F417's verified readouts and projected keys. Measure logical
work. Offline CPU replay cannot establish online latency.

Build shortlists using only the stored keys, plus one date bit for
the two methods that use it. No query date is known.

* **Raw** takes the highest scoring rows overall.
* **Standard** shares the same total slots across dates, scoring each
  row in standard deviations above its own date mean, as in F419.
* **Balanced** takes the highest raw scores within each date, half
  the total from each. Within the resulting list use descending raw
  score when a fallback or literal tie needs a priority.

Give each rule 2, 8, 32 and 128 candidates per quote. Prefer lower
bank slot for equal scores. Once candidates have been selected, use
two readouts independently on exactly those rows.

* **Key** simulates decoding every shortlisted root and encoding
  its returned IDs with the current writer. Choose the highest
  refreshed cosine, settling ties by lower row.
* **Literal** decodes the same roots but skips re-encoding. Choose
  the first candidate containing the query's 16 IDs at any offset.
  With no exact match, choose the first candidate. This comparator
  uses the actual quotation provided to the query encoder. The
  retrieval task makes this shortcut possible. Also report full
  literal search on all decoded roots and original text, settling
  ties by lower row. Original text is unavailable to the learned
  index. Account for the more direct alternative of indexing exact
  text where available.

Count top one, shortlist inclusion, joint top one and exact reading
of all 64 IDs, writing-date shares and literal match counts. Score
ambiguous quotes against the specified record. As a check report
the subset with just one possible record in the bank. All candidates
stay eligible. Charge one full scan per trial, one decode per
candidate, plus one encode per candidate for Key. Report how many
queries per 1,024-row bank make a one-time full rebuild cheaper by
operation count. Assume no caching, and state what changes if
opened records are cached or final decoding is counted separately.

## Qualification and decision

Require the pinned F417 and F419 artifacts and underlying F257
records. Reproduce all 16,384 raw, standardized and refreshed
winners and both per-date finalists. Require the two 512-record
groups in each bank and each assignment. Check exact matching on
the true text with 8,113 unambiguous quotations, all of which
must select their source. Require all 8,192 to match somewhere,
and at most 1% correct sources after cycling the matched addresses
one slot within each bank. Exercise nonaligned matches, duplicate
text, no match, noncandidate isolation and ties on known arrays.
Stop at any failed prerequisite or changed setup.

**Primary** is Balanced Key with eight total slots. Reopening four
rows per date is a small step beyond one each and stays below one
percent of the bank. Require at least 80% of the original-target
top-one gain between Raw top one and full Refresh, with a positive
lower 95% bound on the excess over 80%. Also require intermediate
top one within five points of Raw top one with lower bound above
minus five points. These carry forward F406 and F419's criteria.
A point miss is negative and a bound miss alone is inconclusive.
Require the historical opportunity to reproduce F417's 3,688
original hits with Refresh versus zero with Raw. Compare against
Standard and Raw shortlists with the same budget. Other methods
and budgets are diagnostic. Avoid declaring a tradeoff solved from
literal matching. Report paired intervals on key comparisons.

Use 5,000 paired percentile bootstrap draws, seed 4221. Resample
records within each bank with their quotes and both date assignments
together. These fixed banks and literal queries provide no evidence
of semantic memory. Replay every saved choice and separately verify
the lists, intersections, rankings, intervals and decision on CPU.
Allow 12 minutes per stage and 60 minutes total.
