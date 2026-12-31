# F545 · Score competing passages using the exact words they share

[F540](../00540-recsa-canopy/README.md) reached 1,783 correct
records but chose 745 first at 1,342 comparisons. Scoring every
record with the same key found just 816. Train a cheap final
comparison with direct access to the 16 strongest records.
Compare it **on those same candidates** to selecting with frozen
keys, simple overlap and a learner which cannot compare words.

## Inputs

Use F540's fit and validation windows and frozen F370 vectors.
Read its 49,152 training windows as a bank and 6,144 validation
windows as another. Preserve the original question and record
separation. For each question choose the 15 strongest **other**
records by the folded key in its own split with blocked FP32
multiplication. Add the true record, shuffle positions and
supervise its index. These constructed slates deliberately guarantee
access at fit time. At transfer there is no added record. Treat
these as ranking examples only. No record address, retrieval rank,
eligibility or question ID enters a predictor.

For each 96-ID question and 128-ID record compute the following.

* **Key features.** Cosine of the question to the folded key, to
  each of its 64-ID halves, and the cosine between the two halves.
* **Word features.** Match each question ID to the number of
  occurrences in the record. Ignore IDs without letters using the
  frozen F370 mask. Repeat for ordered adjacent pairs with at
  least one letter. Use F370 training rarity for each ID and the
  average of the two for a pair. For each type measure matching
  question positions, rarity sum, sum of squares, largest rarity,
  rarity sum at positions with multiple record matches, rarity sum
  for repeated terms in the question, count of distinct shared
  terms, and sum of squared rarity over distinct shared terms.
  A shared term means exact equality. No 96 by 128 attention matrix
  is needed. Use sorted terms or counts.
* **Controls.** Reference is the original ordering on the mean
  tree, or F478 RareKeys for the literal index. Cosine uses the
  folded key. Overlap sums the two distinct-term squared rarity
  scores. Combine fits all 20 features. Signal fits only the
  four key features. Words fits only the 16 word features.
  Exchange scores the same candidate set with Combine after
  replacing only its word features by those recomputed for the
  question halfway around the bank. Keep genuine key evidence.

Standardize from training rows alone. Use the same two-layer
per-record MLP in all fits (32 GELU hidden units, one logit).
Fit by cross entropy over the 16 logits. AdamW, decay .01, clip
gradient norm to one, peak .003 at step 96 then cosine to .0003,
16 passes in batches of 256. Use seed 5451 for candidate order,
5452 for minibatches and 5453 for network initialization.
Evaluate at 0, 192, 768, 1,536 and 3,072, retaining minimum
validation loss after the first update. Stop for nonfinite values
or if validation loss still exceeds uniform by .05 at step 768.

## Deployed address test

Use the **unaltered** normal-width mean results of F540. Rank
its 192 visited leaves with F538's exact dot product and address
tie rule to get the top 16. Confirm all its first eight. Also
transfer without tuning to F478's top 16 Rare candidates, where
terms supplied the proposal set. Reproduce both RareKeys slots.
Score all 6,144 queries in each case. Count first hits, inclusion
in two and eight, and diagnostic availability within 16, on
3,072 present cases. Resolve score ties by earlier slate slot.
Record the carried addresses for a subsequent causal prediction
test with and without support. No claim about reader gains yet.

Primary is Combine on the mean tree. Require at least 90 extra
first hits and 90 additional questions with correct inclusion in
two versus Reference, plus at least 30 more first hits than each
of Signal, Overlap and Exchange. All five differences must have
positive lower paired 95% bootstrap limits. Count Words separately.
For secondary transfer require at least 45 additional inclusions in
two versus RareKeys with a positive lower bound. Use 5,000
resamples, seed 5454, stratified by shard with the two views of
each question paired. A point miss is negative, a bounds-only
miss inconclusive.

Charge 16 raw records and any additional vector reads on top of
each original search, and charge the supervised exhaustive mining
separately. No speed or asymptotic improvement follows. Confirm
split hashes and absence of evaluation windows, check exact
terms against a simple counting implementation, candidate
permutation equivariance, updates, old controls and all decision
boundaries before admission. Replay every checkpoint and ranking
and independently verify costs, held-out features, outcomes and
intervals on CPU. Only open data and one seed.
