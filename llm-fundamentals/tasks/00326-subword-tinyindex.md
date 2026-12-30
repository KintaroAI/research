# F338 · Can the parent messages be smaller than a full leaf scan?

[F336](../00336-subword-beam/README.md)'s grouped tree found 64.19% of
the ten nearest passages with 102 comparisons at width eight. Its FP16
interiors required 81,024 bytes of parent and leaf messages per query,
before dictionary access. A full scan of 384 leaf addresses would read
18,432 bytes. Keep the topology and scoring budget and vary only the
internal messages. This is an offline quality and resource comparison
on reused open data. No new training. No closed exam.

## Fixed index, physically packed messages

Reuse both F336 Grouped banks of 384 [F331](../00331-subword-neighborhood/README.md)
leaf addresses. The route starts at the root, scores all children of
the retained parents, and keeps the top B at each of seven depths,
preserving visit order for ties. Open the three 48-byte leaf packets
in each retained terminal node. Test B = 1, 2, 4, **8**, 16, 32, 64,
128, with B = 8 primary. Perform the search without word IDs, positions
or labels. For each arm physically serialize 254 parents per bank and
reopen them. Only the transmitted parent bytes, leaf bytes, topology
and shared tables are available to the search. Decode selected messages
on demand. Keep scoring references and full-bank decodes separate.

* **Half** uses the original 1,024 bytes per node, including the same
  rounding and dot product as F336. The smaller encoders take those
  FP16 centroids, convert to FP64 and normalize. Preserve all 512
  coordinates before writing. The query is the normalized 512-vector
  from the same 48-byte leaf codec as F336.
* **Fit3, Fit12, Fit48** use [F286](../00286-subword-keyrate/README.md)'s
  frozen Synopsis tables. In each of 2, 8 or 32 equal fields choose
  the nearest of 4,096 centers by squared Euclidean distance, lower
  index on ties. Pack 12-bit IDs as in F286. Decode to a unit vector
  for cosine to the original query. Fit48 shares the leaf dictionary.
* **Sign3, Sign12, Sign48** use the first 24, 96 or 384 columns of
  F286's fixed Gaussian projection (seed 2864). Pack one bit for each
  nonnegative projection. Score by number of agreements with a query
  projected and packed the same way once per search.
* **Q64, Q128, Q192** pack all 512 coordinates directly with 1, 2 or
  3 bits each. In units of 1/sqrt(512), use sign alone, four signed
  levels with a magnitude split at 1, or eight signed levels with
  splits at 0.75, 1.5 and 2.25 respectively. Exact magnitude ties
  go up. Zero is positive. Decode magnitudes as 1, 3, 5, 7 in order,
  use only the levels needed, then normalize the vector for cosine.
  No learned scale or per-node side information.

All rates include the actual address bytes. Count the shared codebooks,
sign matrices, node permutation and logical accesses separately.
Report comparisons, stored bytes, query and write overheads, references
to decoded dictionary coordinates and the implications of caching.
Address traffic means requested payload under per-query accounting.
It does not estimate memory bandwidth or speed.

## Full search and damaged controls

Compare all 384 keys using a direct decode outside routing. Also test
two exact full scans using precomputed query-to-dictionary inner
products. For each query and field, compute all 4,096 projections,
or only the occupied IDs recorded at index construction. At query time
unpack the actual leaf addresses, sum the indexed inner products and
divide by the decoded norm, obtained from the sum of indexed squared
field norms. Check every cosine against direct decode. Count active
entries, projections, table storage, and lookups for all variants.

At width eight include the F336 order and 102-leaf random sample as
archived references. Route on the Miswired F336 summaries compressed
with Fit48 and Q128, preserving their true leaf assignments. Compare
those controls with the correctly connected versions. They are
diagnostics. A collapse under a damaged control alone cannot qualify a
message format.

## Decision

Follow F336 on all 768 F328 queries. **After routing**, exclude the 12
occurrences of the query noun. Of the remaining 372 passages 36 are
related. Rank visited eligible candidates only. Give fractional
membership at the tenth-place tie. Precision divides related mass by
ten. Recall divides overlap with the ten from full search by ten,
taking minimum memberships. Unfilled places earn zero.

For **each of nine compressed formats at width eight** require jointly

* recall at least 90% of Half recall,
* precision within three percentage points of Half in either direction,
* fewer than 18,432 bytes in the 78 internal and 24 leaf reads, before
  dictionary access. Flag separately any method exceeding the full-scan
  traffic after charging dictionary references.

Calculate paired margins for recall minus 0.90 × Half, and 0.03 plus the precision gap and
0.03 minus that gap. Aggregate complete galleries
and use F310's 5,000 paired resamples within orientation, keeping
all queries of a gallery together. Report ordinary 95% intervals
descriptively. For screening all nine candidates require the one-sided
lower bound on all three signed margins at quantile 0.05/(9 × 3)
to be nonnegative, allowing 1e−12 rounding. This conservative screen
has a coarse tail with 5,000 draws. Results condition on two shared
trees, one seed and a reused panel. Pick the smallest parent packet
passing the bounds, breaking equal rates by higher point recall then
name. Success means a passing format. If none passes but one clears
all point thresholds call it inconclusive. All point misses give a
negative. The other widths never replace the primary test.

## Before scoring

Bind F286, F328, F331, F336 records and required files. Check F328
exclusions, both groupings and Miswired connectivity. Reproduce all
F336 Half traces at width eight, direct precision for all 768 queries
and full cosine tables by both lookup methods. Verify packed lengths,
all 12-bit values and scalar levels, deterministic projection prefixes,
edit-sensitive decoding, correct tie handling and a damaged synthetic
lookup. Full-width retrieval must recover every reference score under
every format. Require deterministic CPU replay and a separate recount
of the serialized messages, paths, scores, matching costs and intervals.
A failed prerequisite blocks scoring. A mismatch, timeout or nonfinite
result is inconclusive. Cap each command at 1,800 seconds, the campaign
at 90 minutes, CPU use at 12 threads and memory at 12 GiB.
