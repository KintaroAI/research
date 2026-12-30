# F351 · How much of a word group is already in its surroundings?

**CPU only · frozen F326 · 64 known nouns**

[F350](../00350-subword-grouping/README.md)'s 18-byte responses clustered
better in natural stories than in matched contexts. This could reflect
collocations or use rather than identifying the noun. Test whether the
surrounding passages alone still recover human categories. Compare with
the raw token table so we know what a more elaborate tree needs to beat.

## Matched and natural

Reuse the exact 24 occurrences per noun in F330 and F313. Prevent cross-bank
story duplicates and keep F350's word order, centering, cosine, average
linkage, 5,000 shuffled group assignments and nearest other-bank test.
Reproduce the F350 natural and matched primary metrics. No fitting or
new vocabulary. For Initial, Rotated and Adjacent:

* **Context**. Replace each marked noun with the same neutral subword
  before encoding. Bucket messages by the original noun only for
  aggregation. Exclude names, positions, IDs and human groups as
  features. All other subwords remain available. Keep the neutral edit
  from the existing matched tests.
* **No learned encoder**. Average binary bags of subword IDs from the
  same edited text over each noun's 24 examples and run the same test.
  This is a context-only control. Include an intact bag to show how much
  sharing the same literal noun changes geometry.
* **Table**. Use the model's raw 128-coordinate input row for each noun.
* **Isolated**. Encode 16 copies of the noun. Repetition preserves the
  normalized direction of the input row after linear projection in
  this particular bag encoder. Inspect both the 512 continuous scores
  and the 18-byte set of 16 active symbols in these and Context.
  Compare with F350's average of 768 interventions.

## Decision

Primary is Context with binary outputs from Adjacent. F350 showed
39.39% purity in matched contexts. Require at least 0.35, a value
above its own shuffled 99th percentile, at least 37.5% other-bank
accuracy, each direction at least 25%, and six categories above
12.5%. Require at least 0.05 more purity than both Initial and
Rotated with the same neutralization. Record separately whether
Context exceeds the literal context bag by five points. A percentile
miss alone is inconclusive. Other misses are negative. A low score
could result from unnatural text or other cues lost with the edit.
Report results of other comparisons descriptively. The goal is to
attribute F350's group signal, without a superiority claim based on
these repeatedly examined examples.

Verify F350 and F326 hashes, word order, exact original and neutral
messages for both banks, only one edit per passage, no target IDs
left at the marked positions, and at least 32 distinct profiles per
condition. Require replay of F350 primary measures, a direct projection
check and tests of the hierarchy and thresholds. Stop on failure or
after 30 minutes per stage. Rerun and independently recompute the
hierarchies from the saved profiles. No closed materials.
