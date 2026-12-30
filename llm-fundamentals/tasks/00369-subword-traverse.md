# F381 · Find a known phrase and read what follows along one path

[F364](../00364-subword-reencode/README.md) found a parent's
original search key easier to use than its recovered children's
keys. [F307](../00307-subword-descent/README.md) chose a 16-ID
fragment inside one 64-ID root. Here ask a different question.
Given the first eight subwords of an aligned 16-ID chunk, can
one closed **128-ID root** tell which branches to open to get
the following eight subwords?

This tests exact associative recall. The query is supplied word
for word, with no address, answer, passage identity or neighboring
text. It does not ask for paraphrase, prediction of unseen events
or search across roots. No closed exam.

## Writers and questions

Use both frozen [F357](../00357-subword-bitdepth/README.md)
trees at their training precision. Primary Three stores one
192-byte three-bit message per 128 IDs. The FP16 control stores
1,024 bytes. They differ in training and wire. The goal is to
separate access errors from loss of detail.

Take the first 128 subwords of each [F348](../00348-subword-gap/README.md)
window in arrival order. The first 512 stories are pilot only.
Report on the remaining 8,192. Each record yields eight questions,
one per 16-ID chunk. Count every question in original order even
if some prefixes repeat. Report unique-prefix results separately.
Do not supply information across queries. The panel has been used
before and short cues can repeat in training.

## Training

Take 131,072 starts at random from the F257 training stream, seed
3811. Each is 128 consecutive subwords. Encode once, erase the
source and descend from the actual packed root. Save the vectors
at the root and all recovered 64- and 32-ID parents for head
training. Encode each eight-ID query separately with the frozen
leaf writer. No true child packets reach the router.

For each depth predict two normalized 128-dimensional keys from
the current parent. A separate network maps the encoded query to
one normalized key per depth. Use two-layer MLPs with GELU,
1,024 hidden units and per-coordinate training standardization.
Score by cosine times 20. At each of the three depths combine
equal weights on local two-way cross-entropy and in-batch
cross-entropy against all branch keys at that depth. Each query
points to the branch containing its original chunk. Average over
depths. Fit Three, an identically initialized Three with independent
shuffles of the query assignments inside each training story,
then FP16. Use the same ordered batches with 64 stories, eight
passes, seed 3812. Shuffle assignments with seed 3813. AdamW
with 500-step linear warmup to 0.0005 and cosine decay to a tenth,
gradient clip one. No tree weight moves.

Validate greedy location at 0, 500, 2k, 4k, 8k and 16,384 updates.
Stop a real-label fit for location below 25% at both 2k and 4k.
The shuffled control is exempt. Stop on nonfinite values and
limit each fit to 1,400 seconds, all runs together to 4,500 s.
An unfinished primary or shuffled fit is inconclusive. Preserve
complete primary results if the FP16 reference stops.

## Read and price

Greedy scores left versus right on the closed parent, expands
only the path selected and repeats at 64 and 32. Open the chosen
16-ID child to two leaf packets and decode just the second leaf
to return the eight answer IDs. Count all parent expansions,
including both children produced by each, and the written query.
Report beam two using cumulative log probabilities. Keep two
paths until the final choice and decode one answer. Break ties
by earliest address. Verify live traversals against an exhaustive
recount. No predecoded words enter the router.

Compare against full opening and choosing by the count of matched
query positions, an oracle given the correct address but using
the same compressed message, a wrong query from another story and
the shuffled-assignment reader. For wrong queries rotate stories
by half a panel and rotate the eight query indices by each
story's index modulo eight to remove position agreement on average.

Include a task-specific literal baseline with the **same 192 bytes**.
Each chunk stores the first six of eight query IDs as one base-10,000
integer in ten bytes and all eight answer IDs in fourteen bytes.
A key collision picks the earliest matching prefix. Also show direct
addressing if the answer location were supplied. This saves all
answers but cannot recover the missing two IDs per chunk. For full
lossless records compare 224-byte 14-bit text and actual per-record
training-unigram Huffman including record lengths and the shared
10,000-byte codebook. Report checkpoint sizes separately. One lookup
assumes no previously cached decoded text.

## Gates and verification

Primary success requires Three greedy to find at least 60% of
addresses. Require paired lower 95% bounds at least 30 percentage
points above both shuffled and wrong-query controls. Also require
jointly correct addresses and exact eight-ID answers on at least
70% of cases with an exact answer at the known address. Use
5,000 paired resamples of whole 128-ID stories with seed 3811.
Report answer ID accuracy, exact answers with and without the
address requirement, errors by decision and position, and matched
beam and FP16 diagnostics regardless of outcome.

Before fitting reproduce both archived F357 writers and choices,
verify the open panel and same-price literal access, recover the
known address from an exact tree, test shuffling, damage, ties and
gradient controls, and compare live routing with exhaustive replay
on pilot packets. Require at least 100 exact known-address answers
of 4,096 pilot cases per writer and a donor loss of 30 points on
answer ID accuracy. Stop on failed prerequisites. Verify final
choices and answers in a fresh process. Independently check
schedules, inputs, bytes, path decisions, controls, paired bounds
and verdict on CPU.
