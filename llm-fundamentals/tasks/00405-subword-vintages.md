# F417 · Can one reader still find archives from both earlier writers?

[F411](../00411-subword-pairpractice/README.md) carried two formats
through another 12,288 updates. Its Pair decoder read 1,942 original
records and 1,931 intermediate ones out of 2,048 each at known
addresses. [F406](../00406-subword-keydrift/README.md) found a different
problem after just the first 12,288 updates. Practice's search against
the original keys fell from 24.80% to 11.58%. Recomputing the keys
from decoded records reached 39.38%, close to 39.51% from original text.
[F409](../00409-subword-keymap/README.md) recovered only part of
that loss by mapping questions. Test full refresh across two changes
before investigating any cheaper method.

## Fixed histories, frozen models

Use F406's open 2,048 TinyStories records, each with 64 subwords.
Each of its four consecutive 16-subword quotes asks for its own
record among the 1,024 in its bank. Keep both banks intact. Use the
stored 1,024-byte roots from F354 Split and F396 Practice on the same
records. Score F403 First and Latest and F411 Pair after the second
12,288 updates. No archive training, new fitting or closed test.

The current tree and key head encode each quotation on its own.
As in F406, use FP16 projected keys of length 128, FP64 unnormalized
means of four children as record keys, and full FP64 cosine ranking
with ties settled by earlier row. Only the quotation key reaches search.
The old version searches its own bank as the historical reference.
Each current version gets the following comparisons.

* Saved keeps each record's four projections as of its write date.
* Refresh decodes each stored root with the current reader, encodes
  those returned IDs with the current writer and updates only the
  index. Keep every root unchanged, including failed reads.
* Fresh uses the original records and current version for keys and
  roots. This is a same-version reference, unavailable to Refresh.

Cross each old archive separately against each current version. Also
mix the two writing dates within each bank, one record per slot.
Assign even rows to Split and odd rows to Practice, then swap the
assignment so the identical target is scored under both writing dates
surrounded by half of each. Every mixed trial has exactly 512 records
per date and bank. No writer or record ID is supplied to the query.
Count hits on older and newer targets separately, and the fraction of
winners written by each version. This exposes preference for one format
when dates compete. These mixed results are diagnostic.

## Evidence and gates

Verify corpus, weights, source hashes, roots and reads of all five
versions. Require exactly F406's Initial, Cycled, Practice Saved,
Refresh and Fresh ranks from the original archives, including 2,032
Initial wins and only six with cycled keys. Verify each current writer
can reproduce its own archive and its recorded reads of both earlier
archives. Check the four component positions, two banks, and both
writing dates in mixed scores. Require extracted independent quotes
to equal their child projections, even when adjacent text is replaced.
Regenerating keys for every exactly read record must reproduce current
keys exactly. Use known-answer tests for ranks, ties, copied neighbors,
age assignment, joint scoring and decision boundaries. Stop before
ranking new versions if any prerequisite fails. A changed setup
requires fresh qualification.

Report top one and ten, joint top one and exact reading of all 64 IDs,
wins retained from each bank's own writer, counts by bank and position,
and unique-quote top one after excluding queries with another possible
source in the same bank. Keep all candidates. Show Pair against both
alternatives on the same records. Use 5,000 paired percentile bootstrap
draws of records within each fixed bank with seed 4171. Keep all four
quotes together. Intervals condition on this panel and these checkpoints.

Carry over F406's decision margins. Pair Saved must win at least 20%,
stay within five percentage points of each corresponding historical
reference and Pair Fresh, and have both lower 95% bounds above minus
five points on **each** writing date separately. Secondary test Pair
Refresh. On each date it must be within two points of Fresh with the
lower bound above minus two. Where Fresh beats Saved by at least five
points require at least 80% recovery of that gap, with positive lower
bound for the gain less 80% of the gap. Each decision needs both
archives to pass. A point miss fails it and a bound miss alone makes
it inconclusive. Pair Fresh below 20% makes both inconclusive. Read
and joint scores, First, Latest and mixed-age outcomes are diagnostic.

Extract on one RTX 3090. Allow 12 minutes per stage and up to 75
minutes for the campaign. Save raw arrays, rerun in a fresh process
and independently recount rankings, age assignments, joint successes,
intervals and decisions on CPU. Charge a full decode and encode per
record for Refresh. This reused panel tests literal quote retrieval,
not semantic search, open-ended generation or deployment speed.
