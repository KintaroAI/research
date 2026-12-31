# F596 · Can correlated events teach which words to index?

## Why this test

F594 got every local binding with explicit word targets and no
complete reader scenes with answer supervision. For an index we
need to identify the shared feature even without an answer. S33
discounted a common rhythm with a background comparison. Here
test whether excess agreement between neighboring records can
identify a shared key. There is an important simpler explanation.
Within each record, only two words per clause vary. Measure a
non-neural count rule on the same data. Compare shuffled pairings
to tell whether joint observations actually helped.

## Training

Reuse F594's two attention scores, same frozen Qwen input embeddings
and four stored positions. Fit on the two strings of a training
scene with no question, no future record, and no labels or word
classes. Draw one original A and B per scene from the 4,096
training scenes, varying both flips with a fixed seed. Two
clauses in each. The **training** input says only which A and B
arrived together. It never aligns sentences. At test time write
each separately, even when measuring the association.

Each slot has a distribution over observed word identities in
its clause. Reward the covariance of slot 1 across the two events.
Average its distributions across clauses, take the dot product
between paired records and subtract the dot product of batch means.
A ubiquitous shared word cancels. The two local terms use each
record alone. Encourage different words in the two clauses for
each slot by half their squared distance and penalize slot overlap
in a clause by dot product. Use loss

    mean(overlap) - mean(contrast) - 4 * covariance

Use a fixed uniform random permutation of all B records as the
comparison, including the covariance term. Preserve the same rows,
initialization and sampling indices. Seeds 596, 597, 598, 1,024 steps
of 128 examples, AdamW .0003, clip 1, shared model across A and B.
Stop on nonfinite values. Log 0, 64, 256 and 1,024 on the pilot.
No checkpoint selection. No gradients through the reader. The
choice of slot 1 for the common feature is given. Do not infer
that a representation language was discovered from scratch.

Counting rule. Count the excess co-occurrence of each word across
paired training events over the product of its marginal
frequencies. In each incoming clause consider words absent
from the other clause only. Select the greatest excess and then
the first remaining word, breaking ties by appearance. Never see
the other record at write time. Also report this rule with
scrambled training. This is a strong baseline for the grammar.

## Gates

On synthetic distributions confirm that alignment beats a
mismatched batch, a constant shared word contributes no covariance,
duplicating slot content is penalized and a change of clause order
leaves loss unchanged. Compare with a separate scalar calculation.
Require a disposable finite update and matching initial parameters
across paired and shuffled arms. On 32 F590 pilot scenes verify
oracle vectors against compact text for every form. Require
at least 85% of original compact answers and 50% complete scenes.
Check both test vocabularies tokenize as intended. Verify the
no-information score, a perfect answer, swapped answers and ties.
Only open probes, no closed exam.

## Primary address test

Score 128 original F590 held-out scenes and the same changed
verbs and direct syntax as F594. On each of the 124 object
and 122 person pairs, a query supplies an equivalent record,
the distractor exchanges the assignments. Measure strict
paired wins for both possible assignments as in F594 with
the order-invariant sum of elementwise products. Include pure
reorder, changed verbs, both changes and direct syntax. For
the address criterion require at least 90% of pairs for both
sides and every wording, in all three paired seeds. Check
each slot hits the intended word at least 90% on the original
and new verbs. Report the reverse convention too.

To link a reliable address to an actual reader, also require
soft summaries to support at least 70% rows, 44 complete and
13 opposite-order scenes on original and changed verbs,
again for all three paired seeds. Verify explicit control on
the common reader. Credit the temporal pairing only if the
mean complete-scene gain over shuffled seeds is at least
10 points on each of the two forms with a positive lower
paired 95% bound (5,000 scene bootstrap draws with seed 5960,
average seeds inside each scene). Point misses reject the
corresponding claim, interval-only misses are inconclusive.
Do not infer a neural advantage if counting matches it.
Report descriptive results for seed 596 separately. One
synthetic grammar and correlated training batches limit
generalization.

## Stress test

Replace all object, name and color words with a disjoint
16 / 16 / 8 list, preserving records and order. No retraining.
Test whether a learned key transfers to unseen vocabulary.
Use the same compact and English text controls on a pilot
and on the 128 scenes. If a control misses the F590 reader
floors, report slot scores but keep corresponding end-to-end
transfer descriptive. Score all three seed pairs and explicit
lexical weights. Report hard role targets, continuous inputs,
dominant-word hits and first tokens separately. Keep this
separate from the primary decision. Full evaluation replay and
a separate CPU audit are required. This is a local address
test with two candidates. Actual indexing costs require a
growing archive.
