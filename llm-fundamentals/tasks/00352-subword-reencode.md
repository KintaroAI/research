# F364 · Where did the original address go?

[F361](../00361-subword-shortcut/README.md) found that the average
of four original child keys identifies the right parent 58.08% of
the time. Reopening the parent and averaging the recovered child keys
gives just 16.81%. Distinguish a loss of text from drift in latent
coordinates. Check whether the writer can teach the parent directly.

## Same study, different targets

Bind F361 and repeat the exact full search over eight banks of
1,024 open 64-ID parent records. A 16-ID piece addresses its own
parent. Use the same 32,768 original queries. Tie breaking, record
order, emission of FP16 keys, mean precision, cosine scoring,
word interventions, training schedule, rates and seeds are unchanged.
Start the head at the archived F332 Paired 16-ID projection.

1. **Original** and **Reopen** reproduce the F361 teacher targets.
   Compare these with the archived Direct, Shortcut and Shuffled.
2. **Reencode** reads the recovered text through the FP16 children,
   then computes the mean key by applying the original writer to
   each recovered group of 16. Never use correct IDs or query
   identity in that step. Check that an intact 64-ID record gives
   the exact original key. Report token recovery, all-four exact,
   and accuracy for intact and non-intact parents, keeping the
   full bank in the search.
3. **Source** changes one thing in F361 Shortcut training. Supply
   the average of the four original child keys as the target.
   No reopening is required for this supervision or at deployment.
   Use F361's validation stop against Direct, both measured with the
   new target. Repeat its randomized control as **Wrong**.

Check **per-child** similarity between original and recovered keys,
and between original and re-encoded keys. For each pair also look at
how the corresponding 512-coordinate messages match. Stratify on
intact child fragments. Include the shuffled donor control (next
record, same slot). Exclude zero-norms by failing setup. As a
diagnostic, center parent keys and query keys using the mean original
single-fragment key on the 1,024 F361 validation passages, before
cosine ranking. Do not select a method by the centered results.

## Decide

The primary diagnostic is Reencode. Require it to recover 80% of
the **difference** in top-one search between Original and Reopen
with a positive paired lower bound over Reopen. Require exact equality
of Original and Reencode keys for every intact record and at least
1,024 such records. If it passes, text recovery alone cannot explain
the lost retrieval. A result for this self-match does not establish
semantic alignment or next-token utility.

The secondary intervention is Source. Require a recovery of at
least half the Original minus Reopen difference for top one and
positive lower bounds over Wrong and Shortcut. Also report F361's
other-set noun metric and purity for both learned projections and
the re-encoded passage. This comparison alone cannot qualify the
primary diagnostic. Use the same 5,000 paired resamples as F361.
A missed point is negative and uncertain intervals alone inconclusive.

Test the intact and partially damaged cases, masking in stratified
measurements, centered norm stability, teacher mismatch and the
decision boundaries. Require F361 setup and reproduction of all
five original top-one, top-ten and matched word scores before
accepting new scores. Check validation and evaluation from the
archived models again. Audit ranking, differences and the intact
subsets independently on CPU. Report the work of reconstructing
text separately from using a direct head. No closed exam, frozen
tree, 90 minutes per stage on the 3090.
