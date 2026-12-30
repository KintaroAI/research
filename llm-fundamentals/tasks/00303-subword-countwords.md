# F315 · How far do ordinary word counts get on the eight-way task?

Can a count table built from [F299](../00299-subword-adjacent/README.md)'s
exact adjacent fields approach its learned search key on
[F310](../00310-subword-breadth/README.md)? Use CPU only. Do not fit
a projection, tune the statistic on the panel or open the closed exam.
Use verified archives even if a neural comparison was negative.
The count baseline gets the same positive pairs once. F299 also
had a pretrained writer, explicit negative examples and eight passes.

## Fit from the training stream alone

Recreate F299's 1,024 groups of 256 starts on [F257](../00257-subword-corpus/README.md)
and check against the saved offsets. Take exactly the 64 prefix IDs
and following 16 continuation IDs at each start. Include every
occurrence, even in overlapping draws and across story boundaries.

* **Counts**. For every prefix occurrence of ID i and continuation
  occurrence of j, add one to C[i,j] and one to C[j,i]. Repetitions
  multiply, including two contributions to the diagonal when i equals j.
  Require 536,870,912 counts, equal to 262,144 × 64 × 16 × 2.
* **CountsRotate**. Move the continuation rows by +1 within each
  original group, so prefix row r receives continuation r−1 modulo
  256, exactly as in F299. Keep the same marginal counts.

Use one 10,000-dimensional feature per ID. For positive C[i,j],
take the positive part of the natural log of C[i,j] times the table
total divided by the product of the two row totals. All other entries
are zero. Scale each nonzero row to unit Euclidean length and keep
zero rows at zero. Record coverage, including absent IDs and ID
occurrences receiving zero features in the scored excerpts.

Treat each prefix and continuation as its own document, 524,288
fields in total. IDF is 1 + ln((524,288 + 1)/(df + 1)), where df
counts fields containing an ID at least once. It stays fixed under
rotation. For a 16-ID excerpt take the IDF-weighted mean of its token
features, counting every position. Subtract the mean over the same
1,024 validation excerpts as F310, fitted separately per table and
fixed for all edits. Rank by FP64 cosine. Require finite nonzero
centered norms. No labels, positions, word lists or gallery statistics
enter the fit or excerpt representation.

## Identical comparisons

Use the [F313](../00313-subword-filtered/README.md) panel and F310
intact and neutral versions only. Neutral replaces all 768 markers
on both sides with “thing”. Recompute F310 Adjacent and Rotate
from saved key bytes and centers, and Trigram from the original
subword bytes. Check stored scores, votes and gallery rates. Each
query chooses among eight opposite-side candidates with independent
ties split within 1e−9 of maximum. Correctness follows the fixed
category assignment only after scoring. Keep both directions,
per-category accuracies, confusions and ties.

As an explicitly informed diagnostic use just the supplied marker
position with each count table. Compare the unit rows directly
without centering. A zero row gives score zero. Identical neutral
markers must tie at 12.5%. A strong result here would show signal
in isolated words when their locations are supplied. Neither marker
view can satisfy the main comparison.

Use F310's exact 5,000 paired bootstrap draws, seed 3101, resampling
24 whole galleries per orientation and averaging the 16 votes in
each. Report 95% percentile intervals. Require all four conditions
for a positive primary result.

* Counts intact has a lower bound above 12.5%.
* Its paired advantage over its own neutral version has lower bound above zero.
* Its paired advantage over CountsRotate intact has lower bound above zero.
* Counts minus Adjacent intact has paired lower bound above −5 percentage points.

Report the first three separately as evidence of signal. Compare with
Trigram and neural Rotate and report the change on neutralization for
each method, including the paired difference between the Counts and
Adjacent changes. Require a positive paired lower bound to claim
an advantage. A missed margin can be inconclusive. A comparable rate
cannot identify how the learned key works. This is a test of familiar
word groups, conditional on the selected galleries, with no text
reconstruction, timing advantage or general semantic claim.

## Verification and cost

Bind verified F257, F299, F310 and F313 records, offset and stream
hashes, the original panel, edited IDs, neural packets and comparisons.
Repeat checks for known, reversed and tied ranks, repeated-token
products, null rotation, document frequencies and positive PMI.
Save full table digests, marginals, coverage, validation centers,
scores and votes. Report dense unsigned 32-bit count storage, FP64
feature storage, weights, centers, excerpt bytes and saved evidence
separately. Rebuild deterministically and independently recount
the integer tables with a different algorithm, then verify features
used, scores, bootstrap intervals and decisions on CPU.
Cap each command at 20 minutes and stay below 5 GB per process.
Stop for missing or failed integrity checks, any replay discrepancy,
nonfinite values or exceeded budgets. A negative scientific result
remains reportable.
