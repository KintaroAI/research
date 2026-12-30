# F269 · Can untreated summaries find a related word in another story?

## Scope and frozen panel

Test the [F267](../00267-subword-animals/README.md) readers on the
[F268](../00268-subword-holdout/README.md) open panel. No learning,
prompt selection, fitted key or external semantic model. The primary
endpoint belongs to F259 Vector. F259 Mean, F261 Vector (Prior) and
F262 Spread are descriptive comparisons. F258 Dense supplies only
input and contextual controls. Use their exact terminal weights, the
F257 vocabulary and the original BF16 3090 inference in padded
batches of 256. Keep the closed exam sealed.

Lock the F268 verification and preview hashes. Use one-based lines
1 and 2 only as pilots. Lines 3–66 give 64 episodes of eight
independent eight-ID windows. A contains cat, dog, rabbit, horse.
B contains kitten, puppy, bunny, pony, respectively. Each word
appears once per episode. A and B occupy opposite positions 4 and 7.
Query each side against all four opposite windows. The 512 queries
form a **word-family** test. Some fragments mention toys or images.

Repeat as a sensitivity check on the 40 episodes fixed before
model scoring in F268. Drop whole lines 4, 7, 10, 11, 13, 14, 19,
20, 27, 29, 33, 37, 41, 46, 47, 48, 57, 60, 62, 64, 65 for
ambiguity and 56, 58, 66 for balance. Keep 20 episodes per
orientation. This subset overlaps the main panel.

## Views and controls

1. **Intact** uses the original windows. Only the transmitted pair
   is visible to the main retrieval rule. Use FP64 cosine after
   centering each slot on the fixed 2,048 F259 validation windows,
   then concatenate slots in order. Decode from serialized bytes
   alone. Look up only the actual selected IDs in Spread.
2. **Fixed context** keeps the query intact. In each of its four
   candidate contexts, vary just the marker ID across all four
   forms of that side. This gives four separate choices per query.
   Average within query. The edited fragments can be implausible.
3. **Neutral** changes the marker on both sides to the single
   ordinary word ` pet`. Score against original labels to check
   remaining clues. Never credit a decoded marker on this view.

Report controls separately. Use lowercased word-set Jaccard,
aligned IDs, character trigram Jaccard, and absolute distance in
log training count plus one for the target word. Include each
reader's isolated target embedding with evaluator-given position,
unordered input mean and uncompressed contextual half-means,
centered on the same validation spans. These baselines never
supply labels, offsets or features to the message search.
Report paired differences. Require positive lower bounds against
both isolated target and contextual features for any claim of
additional organization over the writer's own features.

As a secondary intact search measure class precision at 1 and 5.
Within each panel pool all opposite-side galleries at the opposite
offset. Drop a whole four-entry gallery if any candidate shares
an F268 content stem with the query. Preserve balance. Require at
least two complete galleries per query. Before scoring, the
minimum was 15 in the full panel and 11 in the stricter one.

## Scoring and decision

Divide one vote equally among top scores within 1e−9. Use the
same fractional rule at rank five when a tie crosses the cutoff.
A zero-vector query ties all entries. Report strict wins, ties,
classes, directions, orientations, collisions and direct decode
coverage. Rank the true assignment among all 24 word mappings.
Use 5,000 paired percentile resamples of whole episodes, keeping
both directions together and the two orientation counts fixed,
seed 2691. Treat intervals as conditional on these four word pairs.

Decode all candidates independently of their labels. Require a
single whole-word marker from the eight forms to read its family.
Invalid, missing and ambiguous outputs fail. Report both the
fraction of selected decodes naming the query's source family
and the stricter joint fraction where retrieval itself was also
correct. Subtract the corresponding uniform four-way rates on
the identical gallery. Count failures in the denominator.

Primary success requires F259 Vector on all 64 intact episodes
to reach 40% top choice with a 95% lower bound above 25%, each
direction above 25% and a positive 95% lower bound for the joint
decoded gain. These are the F267 margins. Report geometry even
if decoded gain fails. No other view or arm can rescue the decision.

Require exact original windows, intervention edits, disjoint stories,
balanced galleries and an oracle, tied and deranged scorer. Test
invalid labels and constant decodes. Check source erasure and
substituted message replay. Rebuild from the frozen states, require
identical features, choices and scores, and independently recount
the primary result from saved bytes. Stop on a missing prerequisite,
nonfinite value, disagreement or command longer than 30 minutes.
