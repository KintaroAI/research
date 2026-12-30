# F356 · Do noun categories survive two more tree merges?

[F353](../00353-subword-placement/README.md) located strong category
geometry in a learned search projection of the 16-ID message. Can we
retrieve the same information at a 64-ID parent, without a pointer
to the original words or their position? Use frozen models on the 3090.

## Embed the same 49,152 interventions

Use the 64 nouns × 768 contexts from F353. In each context insert that
16-ID piece in one of four positions among three unedited 16-ID pieces
from F257 validation. Use validation positions 64i through 64i+63 as
the common background for context i. Overwrite a different quarter
according to a pre-shuffled balanced array of indices 0 to 3 from PCG64
seed 3561. All 64 nouns see identical positions and backgrounds.
These are engineered test strings. The 64 IDs need not form a coherent
paragraph. No labels or category information go into the model.

For Copy, Unpaired, Paired and Detach use F353's encoding. Measure the
whole 64-ID message and the 32-ID parent containing the piece (this
half is known to the evaluator). At each length use three searches.

* **Direct** projects the stored parent by the same key transformation
  that learned to match neighboring 16-ID pieces.
* **Reopen** unpacks down to 16 IDs, projects each child independently
  and averages those keys without identifying the marked child.
* **Pointer** takes only the marked reconstructed child. This is a
  diagnostic with an extra address, separate from Reopen.

Also score the raw parent directly. Use the same FP16 messages as
F353. Average in FP64 over the same 768 contexts at each word and
apply F350's original centering, ordering, hierarchy, nearest noun in
the other set and 5,000 label permutations. For each length check
all decoded tokens, 16-ID span integrity and the inserted noun. Report
position breakdowns and noun substitution integrity for comparison
with word grouping. The primary is **Paired Reopen at length 64**.

## Decision and checks

Use F353's matched requirements for each search. Require .35 purity,
above the 99th permutation percentile, .10 purity gains over both Copy
and Unpaired, at least 37.5% category hits, 25% in each direction
and six categories above chance. Require at least 95% of inserted
nouns and 95% of the marked 16-ID pieces to survive. A missed point
is negative. Only missing permutation evidence is inconclusive.
Report the same rule for Direct, Pointer and the raw parent as
diagnostics. Report whole-passage accuracy separately. No reranking
or training. No per-passage semantic claim.

Before admission, bind F353. Recreate the four models' prior
16-ID matched keys. Verify position balance, matched backgrounds,
unchanged distractor tokens, complete leaf grouping and exact
agreement with the prior 64-ID packet writer and reader. Test
the three readouts on synthetic inputs where choosing a child gives
different behavior from averaging. Reproduce the prior category
controls and decision boundaries. Stop on nonfinite data, mismatched
packet inputs or after 90 minutes per stage. Recompute from saved
weights, recount all hierarchy and recovery decisions independently on
CPU. Keep the closed exam sealed.
