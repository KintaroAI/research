# F339 · Do selective reads survive a 256-fold increase in bank size?

**30 December · no fitting · open TinyStories only**

[F336](../00336-subword-beam/README.md) used two hand-balanced 384-record
banks. A grouped tree found 64% of the nearest ten at a cost of 102
compared vectors. At fixed beam width the number of comparisons increases
logarithmically with the number of records. A harder question is whether
the quality holds up. Keep the same addresses and use ordinary continuous
stories as the candidate bank.

## Fixed model and open stream

Use F331's 768 intact 48-byte Fit query addresses without any change.
Construct candidates from the first 98,304 disjoint, consecutive 16-ID
windows of F257 report.bin. Keep punctuation, duplicates and seams,
including windows that straddle stories. Stop if any entire query occurs
as a candidate. Query selection and corpus selection are independent of
ranking quality. Use the same F284 Synopsis on a 3090, F310 centering,
F286 dictionary, F312 encoding and decoding. Require identical reproduction
of all 768 Fit query bytes before building the index. Reopen the first
384 candidate addresses to establish dimensionality, active keys and
nondegenerate outputs. Require at least 300 distinct addresses, all
norms within 0.001 of one and correct self-retrieval for every query
against itself with ties counted as matches. No other data-dependent
qualification. Repeat the 384 encoding within the full batch.

## Retrieval at five scales

Use prefixes of 384, 1,536, 6,144, 24,576 and 98,304. Build two new
balanced trees at each prefix without using queries or word labels.
Use F336 Order and Grouped, frozen normalized sums as FP16 interior
vectors and three keys per terminal group. Grouping uses the same fixed
five balanced partitions per node. Stable ties in original order.
Preserve the scalar inner products and count both kinds of vector score.
No post-search noun filter on this ordinary bank. A query's own words
are valid here. The earlier F336 rates on distinct words and the new
ordinary results cannot be directly compared.

Run widths 1, 4, 8, **16**, 32 and 64. For each depth retain at most that
many candidates. Compute a full ranking only as a reference. Match the
ten nearest 48-byte keys by overlap of fractional top-ten membership,
dividing by ten even if fewer than ten records are visited. Give equal
credit to cosine ties within 1e-9. Use the exact expected top-ten recall
of a uniform sample of as many leaves as the entire comparison count,
capped at the bank size. For continuous scores without ties this is
budget divided by bank size. Handle ties by assigning a stable random
priority shared by both rankings for this control. For the smallest bank
verify full-width recovery on both trees for all queries. Count work
for the tree alone separately from audit and full benchmark passes.

Additionally measure the mean fraction of the ten results containing
the same marker ID, and another marker from the same group **without**
the query marker. These are literal diagnostics on the ordinary passage.
No assumption about the relevance of an unmarked candidate. Include
all sections of the open gallery and per-group recall. Do not claim
next-token improvement, semantic agreement from word matches alone,
or deployment latency.

## Gate and checks

At **98,304 and width 16** require recall at least 50% with fewer than
1% of full comparisons. Require positive paired lower 95% bounds over
source order and the uniform reference, plus a 95% lower bound of at
least 50%. Resample F328's 48 complete query galleries in orientation
strata for 5,000 draws. These intervals apply to one corpus and index.
A point miss is negative. An interval miss alone is inconclusive. Even
a success would not show constant recall as N tends to infinity.

Before searching require source hashes and reconstruction of the
smaller F336 topology, paths and returned IDs for the primary beam.
Verify exact and scrambled synthetic controls, balanced partitions,
query direction, top-ten ties, no reads of unvisited entries, byte counts,
depth budgets and acceptance thresholds. Repeat from pinned inputs.
Recount on CPU using the packed keys, placements and visited paths.
Stop on failed input checks, nonfinite values, replay differences,
or 60 minutes per stage. Bound CPU threads to four. Account separately
for preparation, full-query reference, memory and conditional search.
