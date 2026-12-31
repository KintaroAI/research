# F540 · Can a learned parent help a much larger passage tree?

On the 384 name probes of [F533](../00533-recsa-branchread/README.md)
a learned parent improved access but the selector lost much of the
advantage. [F538](../00538-recsa-chain/README.md) found a stronger
anchor for whole stories by combining consecutive 64-ID passages at
write time. Keep its query, combined leaf key, grouping and exact
candidate score. Can learning better summaries find more **actual
winners** among 49,152 records at a constrained search width?

## Train on separate text only

Use F257 train and F441 paragraph markers. A support scan found
about 15,000 intervals of at least 324 subwords per 75 million
training tokens, before deduplication. Draw one internal window per
eligible interval. Use 128 for the record, omit 96 and take 96 for
the question. Use seed 5401. Keep 49,152 training rows from the
first 300 million IDs and 6,144 validation rows from the rest,
disjoint by both record and question. Verify no overlap with
F478's full records or exact queries. Reuse of earlier models'
training data is intended. No open test windows enter fitting.

Freeze F370 Random. Encode each half of a record separately, sum
their two unit directions in FP16 and normalize for partitioning.
Apply F426's five-round median partition within each 3,072-record
bank. Make four permuted passes over the fit split for 64 banks
and one over the validation split for two more. Each tree has
1,024 groups of three, summarized by their means. Keep those
groups unchanged. Above them use a common parent operation over
two equal-size children. Normalize each result when routing.

* **Mean** uses the old normalized sums everywhere.
* **Local** starts each merge from the arithmetic means of all
  leaves below the two children. It may correct the resulting
  parent but no correction enters the next merge.
* **Recursive** lets each correction propagate into the next merge
  as in [F529](../00529-recsa-branch/README.md). Both learned
  methods use the same 49,536 parameters, symmetry, arithmetic
  mean initialization and training schedule. Only propagation differs.

Train for 8,192 updates, one bank per step, 128 distinct questions
per update, identical schedule in both arms. Cross entropy at all
nine binary levels above triples (512 to two candidate groups),
cosine divided by .07, equal weight per level. Use AdamW at a peak
.0005 after 256 warmup steps, cosine decay to .00005, decay .01,
gradient norm cap one. Seed 5402 for schedule, 5291 for identical
initialization. Track held-out loss on both banks at 0, 512, 2,048,
4,096 and 8,192. Use terminal weights. Stop for nonfinite values,
unusable source, or mean held-out loss above 125% of Mean before
the terminal step. A carried vector with vanishing or unbounded
norm in the evaluation tree is also a failure. Record depth-wise
information on the sizes of the messages.

## Frozen, equal-width transfer

Use exactly F538's Fold layout and FP16 vectors, now with 14
levels and 16,384 bottom groups. Score just the visited nodes,
then rank the original reached leaves using F538's magnitude
convention. Test each method with widths 16, 32, 64 and F538 Wide.
Primary is Recursive versus Mean at width 64, 1,342 comparisons.
Report coverage, first hit, among-eight, and whether the exhaustive
best-scoring leaf survived. The exhaustive scan is a diagnostic
charged separately. Search both F478 banks without eligibility,
then count the 3,072 paired source-present questions as in F538.
Exchange Recursive sibling vectors in width 64 as a damage test.

Require at least 60 extra sources reached and 30 extra first hits
with positive lower 95% bounds on each. Compare Local identically.
Call recursion preferable only for a positive lower bound versus
Local on first hits. Test the practical half-cost alternative of
width 64 versus Mean Wide with a loss of at most 30 first hits
including the lower bound. Apply this separately to both methods.
A point miss is negative and a bound miss alone inconclusive.
Use F538's 5,000 paired resamples of whole questions stratified
by shard. Report losses and gains, storage, arithmetic and build
time separately from score count. No reading or streaming claim.

Check all references and exact F538 Fold finalists before training.
Require correct order, original leaf scores, exact initial means
to numerical tolerance, real parameter updates, a protected locator,
symmetry, independent membership reconstruction and a known
damaged input. Audit every decision and training checkpoint with
fresh replay, independent CPU scoring, budget checks and bounds.
Use only open data, one fit seed.
