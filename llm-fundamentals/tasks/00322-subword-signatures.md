# F334 · Can a few shared IDs give a more selective signal?

**CPU only · reused open data**. [F330](../00330-subword-referent/README.md)
showed natural transfer of one label-selected ID per group, but only
three of eight groups passed its breadth test. Some unrelated words
activated these IDs more often than the intended words. Test the size
of the selected set and how we rank IDs. Use the same already examined
panels. Results are exploratory. Keep the closed exam sealed.

## Learn the readout on F313 only

Use the frozen [F326](../00326-subword-lexicon/README.md) Adjacent,
Initial and Rotated encoders. They write 16 IDs per excerpt out of
512 possible. Use only the 768 natural F313 excerpts, four words per
group with 24 occurrences each, to choose IDs per group. Compute the
fraction of occurrences containing each ID separately for each of
the four words. Also compute its rate on the 672 excerpts of other
groups. Rank IDs by one of two fixed rules.

* **Prevalence** uses the mean of the four rates minus the unrelated
  rate. At one ID this must reproduce F330.
* **Consistency** uses half the mean plus half the minimum over the
  four words, minus the same unrelated rate. The minimum penalizes an
  ID responding to just one member. Retain some credit for the mean
  since requiring presence across all four could discard rare signals.

Use exact integer arithmetic, lower ID on ties. For each rule retain
the first 1, 2, 4 or 8 distinct IDs per group. Different groups may
share IDs. A group's score is the count of its IDs present in the
excerpt. Split votes equally on ties within 1e−9, including all zeros.
Normalize to fraction of IDs when reporting activation rates. These
readouts use labels, with no model training or gallery filtering.

## Classify, compare and intervene

Use the same 768 F330 natural held-out stories, “thing” versions and
all 64 marker insertions per context. These words can be familiar
from ordinary TinyStories training. Edits can be ungrammatical.
Recompute F330's decisions from archived addresses. Verify that all
markers, edits and packet bytes agree and replay both complete panels
through F326 before any new scores. Reject a bad packet, label or
orientation, or a failed check.

1. **Classification.** Pick one of eight groups. Score intact and
   neutral natural windows, 32 new and 32 familiar insertions. Compare
   exact matched context versions. For F330's breadth test require
   higher mean activation on natural positives than other groups,
   and at least three of four new members with mean activation above
   both “thing” and the mean on the 28 unrelated new words.
2. **Unrelated responses.** For each of the eight groups and each of
   768 contexts compare each of its four fresh words with each of 28
   unrelated words in the identical context. Score the proportion of
   times that group's detector fires more strongly on its member,
   counting ties as half. Equal weight to every comparison. Chance
   is 50%. Also record which unrelated words give the highest mean
   activation, and how many group members exceed that highest mean.
3. **Specific deletion.** Retrieve in F330's eight-way galleries by
   literal intersection of the original 16 IDs with the opposite
   addresses. For each of the eight detectors separately erase its
   selected IDs from all queries and candidates without refilling.
   Measure the intact score minus erased score for queries of its
   own group and, separately, for queries in the other seven. Repeat
   the erasure with control IDs frequency-matched on the natural
   test addresses, without labels. Use F330's descending frequency,
   nearest count and lower-ID tie breaks. Exclude the union of all
   eight selected sets at this size and rule. Match without replacement
   within a detector. Allow reuse between detectors. Compare the
   own-group loss minus loss elsewhere with the same difference for
   matched controls. Report the marginal mismatch. This measures
   dependence of retrieval on a set. The model has no opportunity
   to relearn.
4. **Two full prototypes.** As a diagnostic compare all 512 binary
   presences to all 512 continuous scores immediately before the top-16
   choice. Use the same F326 encoder and exactly the same natural and
   edited contexts. Average each type of vector over all 96 F313
   support excerpts in the group. Score by cosine to that mean in
   FP64. Both prototypes use labels. These are unrestricted references
   for classification, with no erasure experiment. Distinguish
   per-excerpt bytes from storage of the common reference vectors.

## Decision

Fix four consistency IDs as the primary condition. Four permits a
small set of partial cues, and the larger and smaller sets diagnose
sensitivity. Compare with one prevalence ID from F330. Use F310's
5,000 paired gallery resamples stratified by orientation (seed 3101),
aggregating all versions of a context and all deletion conditions
within its gallery before resampling. Confidence intervals condition
on the 32 target words, matches, choices and single model seed.

* Require four consistency IDs to give positive paired 95% lower
  bounds over one prevalence ID for natural classification, fresh
  insertion classification and matched-context pair accuracy.
  Natural classification must beat its neutral, Initial and Rotated
  controls by positive paired lower bounds. Require at least four
  groups passing the F330 breadth test.
* Require positive paired lower bounds on own-group retrieval loss,
  loss in the intended group minus the loss elsewhere, and that last
  difference minus its matched-control counterpart. Require mean
  absolute frequency mismatch over all 32 assignments at most two
  percentage points, as in F330.
* Also report the two separate comparisons of four prevalence IDs
  against one and four consistency IDs against four prevalence IDs.
  This distinguishes the size effect from the choice rule. Test the
  incremental benefit of consistency separately with the same three
  transfer differences at fixed size. The 2 and 8 choices cannot
  substitute for the four-ID test.

Joint success requires both transfer and deletion criteria. A completed
transfer miss or an adequately matched deletion miss is negative.
Unresolved matching after a transfer pass, timeouts, failed audits
or replay mismatch are inconclusive. Keep the narrower results
regardless of disposition. Check an oracle, a constant response,
an unrelated high-response distractor, deterministic matching, split
ties, controlled deletion and signed paired intervals. Require CPU
replay and independent recount. Cap each command at 1,800 seconds
and the study at 90 minutes.
