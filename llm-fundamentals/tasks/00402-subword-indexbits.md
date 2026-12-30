# F414 · Smaller search keys with the same exact stored text

[F408](../00408-subword-payload/README.md) found the original text
could take about 76 bytes per record including direct access, while
a single FP16 leaf key cost 256 bytes before parent vectors. Try
spending fewer bits on the index. Do the benefits of the learned
search survive?

## Only change stored coordinates

Keep the grouped F386 indexes, order within each three-record leaf,
and uncoded queries exactly as written. Replay the open 3,840
stories across the two 24,576-record banks. Each has one trial with
the source present and one with it missing. Compare three storage
schemes. Do not rebuild groupings after rounding.

* **Full** uses F386's 128-coordinate FP16 keys and node summaries.
* **Four** uses four bits per coordinate everywhere in the stored
  index. Normalize each stored vector, quantize uniformly between
  −3 and +3 times 1 divided by the square root of 128, clipping
  outliers to endpoint bins. Pack the integer IDs. Unpack each to
  the bin midpoint, then normalize and round to FP16 for inference.
* **Two** uses the same procedure with two bits per coordinate.

Retain the original 32-bit layout. Queries use exactly the same
full precision as in F386. Search at width 64. Score all visited
branches and the terminal 192 records using only the stored bytes
and those queries. Break ties exactly as in F386. Unpacking all
records into a temporary array is allowed for the reference
implementation. This is a test of serialized storage, with no
claim about speed or peak RAM.

Price both finalists from their exact 64-ID payloads and use the
frozen rule from F386 and Soft from F392 over the protected
96-subword query. No calibration or training. Reuse F408's
lossless payload with overhead for total storage accounting and
score the same 32 targets with true preceding IDs. No query or
source identity, membership, later target or location enters the
decision. Save packed keys, selected records, likelihoods and
all choices. Report accuracy of the two-candidate shortlist,
winner changes, agreement of admissions and total storage at
each price.

## Decision

Primary Four must reduce index bytes including the layout by
at least 70%, maintain source coverage among two candidates
within five percentage points of Full, retain 80% of present
savings and preserve missing savings above −.001 bits per ID.
Require paired lower bounds above −.05 on coverage, zero on
savings minus .8 Full and −.001 on missing savings. Compare
Two separately with identical criteria. Use F408's 5,000
paired draws over 3,840 stories, seed 4081. A point miss is
negative. A bound miss alone is inconclusive.

Reproduce the original F386 top four, branch paths, pricing and
F408 mixture on 32 trials per bank before admitting. Check
packing with a separate bit reader, the extreme and middle
bins and identical-key ties. Check opening all leaves against
a full scan on 16 examples. Require identical Full routes and
likelihoods over the complete panel. Repeat all inference
and run an independent CPU recount of bytes, choices, probability
mixtures and paired decisions. GPU 1. Stop on setup failure,
replay mismatch or the campaign limit. No closed tests.
