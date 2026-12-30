# F349 · Do retrieval neighbors predict what comes next?

[F339](../00339-subword-indexscale/README.md) found 72.34% of a
full scan's top ten at 430 comparisons. It measured lookup in one
address space. Test the missing link to prediction using the next
subword of each retrieved passage as a vote. Keep all weights fixed,
do not insert any passage into the reader, and keep the closed exam
sealed.

## A fixed datastore and separate query stories

The store is F339's 98,304 consecutive 16-ID records from the beginning
of the F257 open report stream. Attach the ID immediately after each
record as its value, including across boundaries. Keep arrival order,
repeats, punctuation and all records. Retain the same 48-byte addresses
and recompute the continuous 512-coordinate keys from frozen Synopsis
with the F310 center. Check that encoding regenerates the F339 packets.

Use the disjoint shard-41 [F342](../00342-subword-resume/README.md)
story windows in their original trial order. Retain all 512 pilot and
8,192 evaluation stories as distinct groups. Query at offsets 160, 168,
176 and 184 in the 192-ID window. Give the frozen [F258](../00258-subword-dense/README.md)
reader IDs from offset 64 up to each target, including earlier true
tokens. For each lookup take only the last 16 observed IDs. This gives
2,048 pilot and 32,768 evaluation predictions. The store never receives
a query or any of its answers. Verify separation of canonical sources
and observed 96-ID queries. Short word sequences can still repeat.
These are reused open studies, including F342 scores on the same
targets. No claim of unseen benchmark generalization.

## Look up evidence before scoring

Compare these matches to the unchanged F258 distribution.

* **Float** searches all 98,304 normalized continuous keys by cosine.
* **Packed** searches all 98,304 keys after the 48-byte F286 codec.
  This is the primary test of whether the stored compact keys are useful.
* **Beam** uses F339's width-16 grouped tree, 382 FP16 route scores
  and 48 individual packed key scores per query. Look up and score
  only those selected records. Compare with Packed on the same queries.
* **Literal** chooses the longest nonempty matching suffix of the
  16-ID query and votes uniformly over all matching records. If no
  final ID matches, use the store's full continuation distribution.

The three cosine methods average the ten best records uniformly.
Resolve ties by ascending original source position. Pass no next ID
to search. For every method, keep selections fixed and replace values
by one common random permutation (seed 3491) as a damaged control.
Publish the fraction of queries where the correct ID receives any vote
and the mean assigned probability. Also report loss by longest matching
suffix, grouping lengths 0–1, 2–3 and 4–16, with the exact 16-ID subset
shown separately where available. Do not select on these groups.

## Choose or reject the memory on the pilot

For a vote distribution M and reader P, score (1 − λ)P + λM on the
true next ID in bits. Select the smallest minimizing weight among 0,
0.001, 0.005, 0.01, 0.02, 0.05, 0.10 and 0.20 on the pilot separately
for Float, Packed and Literal. Beam inherits Packed's weight. Each
damaged control uses its matching intact weight. Zero rejects deployment
of that memory. Record the full pilot curves and lock the choices
before evaluating. Report a prespecified 1% mix, including damaged
controls, for diagnosis even when the pilot chose zero. This fallback
cannot turn a rejection into a pass.

Use F258 minus mixed loss so positive means improvement. Require Packed
to select a positive weight, save at least 0.005 bits/ID and beat its
permutation. This is a small practical screen, about 0.2% of F342's
pilot suffix loss. Require positive paired 95% lower bounds for both
gains. A point miss is negative and an interval miss alone is
inconclusive. The other comparisons are diagnostics. If Packed passes,
check whether Beam saves at least 70% of Packed's gain with a nonnegative
paired 95% lower bound on Beam gain minus 0.7 times Packed gain.
Report direct differences with Float and Literal. Never claim an
advantage over literal matches without a positive paired lower bound.
Use 5,000 paired bootstrap draws of 2,048 story quartets (seed 3492),
keeping all four targets and all methods together. No pilot selection
or bank variation in those intervals.

## Qualification and verification

Bind all model, text and data hashes. Verify the F342 splits, target
alignment, source separation, clean and permuted value histograms,
F342's pilot suffix cost and F339 keys and paths. Test a stored query
with a known following ID and a deliberately wrong label, exact
self-neighbor searches, suffix backoff, tie handling, mixture endpoints
and a pilot rejection. Perturb later IDs and check that the first
forecast and key stay fixed. Stop for any setup failure. A zero pilot
weight is a valid negative finding, with only diagnostic comparisons
for that arm. On the evaluation partition reproduce F342 suffix costs.
Save the selected IDs and votes, replay deterministically and independently
check lookups, chronology, selected weights, loss, intervals and decisions.
Timeout, nonfinite scores or disagreement are inconclusive.

Use the source GPUs for brief frozen inference, each capped at 25%
of device memory. GPU 0 (3090) generates the F339 keys. GPU 1
(4090) supplies F342's reader predictions.
Use CPU lookup with at most eight threads, 12 GB host RAM and a
3,600-second cap per command. Allow 120 minutes total. Price the
datastore, directory, dictionary and comparisons separately. Do not
infer serving speed from the count.

## Qualification amendment before retrieval

The first reader check on GPU 0 produced 2.38777208084 bits per ID
on F342's pilot, missing the archived 2.38814901619. This stopped
qualification before computing any neighbor votes. Reproduce each
model on its original GPU and keep the same strict reader check,
controls, source positions, decision and mix grid.
