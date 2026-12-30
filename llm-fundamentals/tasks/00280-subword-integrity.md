# F292 · Which subwords can still be read after recursive training?

[F288](../00288-subword-edits/README.md) exposed a specific risk. Both
F263 readers missed the first ID in every one of 320 Kate-initial test
strings before editing. F259 had read it. Test whether this extends
beyond the names that suggested the question. Keep the closed exam
sealed. No training, reader selection or new hyperparameters.

## Frozen comparisons

Compare the F259 → F263 Mean chain first, the same Vector chain second,
and F263 Mean → F279 Trained as a deeper follow-up. Use the two slots
of each reader's own eight-ID leaf. Match the same inputs and all
positions. A difference over training cannot isolate the effect of
recursion from additional training time, sampling or optimizer changes.
Use the RTX 3090, original BF16 Flash computation and FP16 packet.
A reconstructed ID is the argmax over the original 10,000 text IDs.

In each of four fixed eight-ID carriers substitute **every** ID at
**every** position, one ID at a time. Preserve leading spaces.

* “ Tom saw a cat near the tree.”
* “ Lily found a ball in the grass.”
* “ They went to the park for lunch.”
* “ It was a cold and windy day.”

This gives 32 observations per ID and 320,000 leaves per reader. Keep
every row, even an unchanged marker, a partial word, invalid standalone
bytes or nonsensical text. This intervention tests copying a symbol in
fixed contexts. It cannot by itself demonstrate forgetting in stories.

Call an ID **missed** if it is never the top choice at its marked
position across those 32 trials. Call it a **loss** if a previous
reader recovered it at least 24/32 times and this reader missed it.
Count reverse changes symmetrically. Also report total trial accuracy,
first-position misses and losses (0/4 following at least 3/4), per-position
rates, bins of hit counts, fallbacks and cases still ranked in the top
five by the number of strictly higher logits. Count ties explicitly.
For all ID-level results give F257 training bands 0, 1–99, 100–999,
1,000–9,999 and 10,000+. Unseen vocabulary entries never establish
loss of a trained skill. Keep separate before/after counts for all
10,000 including those present in neither training nor test.

## Same tokens in real stories

Take complete non-overlapping 256-ID blocks in order from the F257 open
report. Drop only its final 214 IDs. Use exactly the first occurrence
of each represented ID, weighting types equally. This yields 7,808
natural markers independent of synthetic success, including 5,255
with at least 1,000 training occurrences. Also show all occurrences of
space-prefixed Kate (ID 8281) and plain Kate (9451) separately, without
adding them to the balanced counts. Multiple occurrences can describe
the same story.

Keep each marker's true surrounding 256 IDs. Independently read the
containing packet from each available depth. For F259 this is the
leaf. For F263 read 8, 16, 32 and 64. For F279 Trained read those
plus 128 and 256. Deeper openings use only the one serialized ancestor
and free descent. Evaluate the original target after all choices
are made. Record each marker's own first-occurrence outcome, leaf
position and differences relative to that reader's leaf. Preserve
both failure and recovery at each height.

## Decision

For the **primary** Mean F259 → F263 comparison use all 5,281 IDs
with at least 1,000 training occurrences **except** the 16
space-prefixed F288 actor names, including Kate. Keep all names in
separate diagnostics. Define a material, corroborated regression as

1. At least one ID in 200 lost on the marker panel, with more losses
   than gains. This is a practical screen for a risk extending beyond
   a single example.
2. At least half of the lost IDs represented in the natural panel
   also change from correct to incorrect on their first occurrence.
   Require at least 20 represented losses before asserting this part.

A positive result flags damage. With fewer than 20 natural losses
available for corroboration after passing the first gate, the combined
claim is inconclusive. Otherwise a missed gate is negative. Keep exact
counts even below threshold. Apply the same diagnostics to the secondary
chains. These are descriptive censuses of fixed probes, without an
assumption of independence between tokens. Never equate zero hits in
these contexts with impossibility of recovering an ID anywhere.

For the first 10,000 rows of the tied text embedding and output table
compare L2 norm before and after, relative norm, displacement and
cosine by group and by outcome. Show examples of wrong outputs and
natural context. The same rows affect encoding and decoding. Movement
or a low norm alone cannot determine which path caused an error.

## Checks and budget

Verify upstream files and F257 frequencies, all carrier strings and
natural positions. Exercise constant answers, perfect copy, marker
replacement at the first and last positions, permutations, damaged
packets and threshold edges. Read archived examples through each source
checkpoint. Require at least 99% agreement with archived leaf predictions
and at least 95% leaf accuracy. Report any packet differences across GPUs.
Require exact replay on the same card and compare the full-depth path
with the corresponding archived F279 openings. Verify that source
erasure leaves decoding unchanged and that packets follow permutation.

Save marker decisions, target ranks, opening predictions, example packets
and SHA-256 of all serialized message streams. Verify all on fresh reload.
Independently reconstruct the marker panels, read the tied tables from
the checkpoints, and recount paired outcomes, bins and verdict on CPU.
Stop on a failed prerequisite, nonfinite values, replay disagreement or
any command longer than 15 minutes. Use only blocks needed for the
specified natural markers.
