# F310 · Does learning from raw text organize eight new word groups?

[F290](../00290-subword-neighbors/README.md) matched different
words for four animals. Expand the problem to [F309](../00309-subword-categories/README.md)'s
32 words in eight categories. The words can be familiar in training.
The groups are new to this evaluation. No category labels, word list,
positions or answers enter encoders or similarity search. Keep all
weights frozen. No closed exam.

## Input amendment before any inference

F309 found 25 exact training matches in 768 snippets and failed
its gate. Do not run on that panel. Require the first fully eligible
[F313](../00313-subword-filtered/README.md) panel, built with
deterministic training exclusions, the identical pairs, positions
and thresholds. Block on any remaining overlap. The original task
is preserved at commit `05f31f20`. All model comparisons, statistics
and decision criteria remain unchanged.

## Compare learning signals

Test [F299](../00299-subword-adjacent/README.md) **Adjacent** as
primary, with Rotate and Protected. Contrast against F263 Mean,
F284 Next and Synopsis, F289 Both and F258's contextual and input
means. Include character-trigram Jaccard and an informed control
using absolute differences in log training frequencies of the
supplied marker. Compare raw and projected messages of each tree
when applicable. Only the projection counts for the adapted models.
Scores use centered FP64 cosine. Use a separate mean for each
representation on F263's validation set of 1,024 sixteen-ID
fragments, shared across edits. Split ties within 1e−9 of maximum.
Compare eight destinations on the opposite side independently
for each query, with both directions. No assignment constraints.

There are 48 galleries of 16 stories. Markers differ within every
matched pair. Test each intact query and its original alternatives.
Replace both sides' markers with “thing” for a neutral control.
Also rotate candidate markers among contexts by every cyclic
offset. In each rotation the correct location follows the marker.
This diagnostic uses the same 8×8 matrix shape while breaking
the natural link between class and context. Report the mean of
the seven nonidentity rotations. Also compare each of the eight
candidate words inside the **same** candidate context, averaged
over all eight contexts. These edits may be ungrammatical. Only
intact and neutral text enter the decision.

## What does the winning packet actually say?

For all trees save one 1,024-byte FP16 root per 16 IDs. Project
it for search, then open the chosen packet using its own tree
without the original text or key. Count correct location, correct
location times marker recovery in its original position, and
correct location times exact 16-ID recovery against **all** queries
on intact texts. Inspect per-group and per-direction rates,
confusion and top choices. Report text recovery with known
locations. Rotate stored packets by one inside each set of
destinations to check donor damage. There are just 28 bytes of
original 14-bit text per fragment. Exclude model weights.

## Gates

Compare whole galleries with 5,000 paired bootstrap replicates
within marker orientation and seed 3101. **Adjacent** must reach
25% correct, twice chance, a lower bound above 12.5%, both
directions above chance, at least six of eight groups above chance,
and positive paired lower bounds versus its own neutral view,
Rotate, F263 Mean and character trigrams. Require no packet above
5% share and summed centered variance of at least 0.001.
Require a positive paired lower bound to claim any advantage.

Score Protected on the same gates. An additional positive finding
requires its joint exact return to beat 20% and have positive paired
lower bounds over uniform selection with those same reads and
over Adjacent's joint return. Require over 90% of marker IDs readable
when their locations are given. Keep these results separate. These
are exploratory comparisons on eight familiar word families,
without a correction for the optional comparisons.

## Verification

Use F299's 3090 with F303's inference shape. Require exact F299
animal key replay and F303 reference choices on at least 98%
of the original animal queries across cards. Bind all weights and
F313's verified panel. Check counts, permutations, ties, chance,
label rotations, known marker matches, donor behavior and source
erasure. Save physical keys, predictions, examples, edited IDs
and all scores. Require exact same-card replay and an independent
CPU recount of gates, choices and comparisons.
Stop for failed sampling, control mismatch, nonfinite results,
failed verification or commands longer than 30 minutes.
