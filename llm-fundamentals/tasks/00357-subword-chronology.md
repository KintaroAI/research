# F369 · Can the dense reader recover missing chronology?

[F359](../00359-subword-ordering/README.md) showed that ordering
four pieces is much easier when they touch. Separate a limitation
of the tree's scoring method from difficulty that also affects an
ordinary reader. Use [F258](../00258-subword-dense/README.md) as
a reference, without treating it as an upper bound. No changes
to model weights or evaluation text. Keep the closed exam sealed.

## Identical information

Use F359's exact shuffled pieces, with no time or story labels.
Test the same 8,192 touching, 8,192 gapped and 6,291 sentence
opening cases. Each piece has 16 subwords. All three panels use
the same ranking rules. Neither model sees hidden words. The
language model receives the uncompressed IDs and evaluates all
24 orders left to right. It sees four pieces directly concatenated
even when the true source had interruptions. It was trained to
predict continuous text, so this is a deliberately imperfect
reference. The tree uses F359's frozen Split with student targets.

For each order, score each ID in bits given the preceding IDs.
Use F258's smoothed training unigram distribution for the very
first ID. Compare the following fixed choices.

* **Full** minimizes total cost across the 64 IDs. This is primary.
* **Inside** ignores the costs of the first four IDs in every
  piece but keeps those words in context. This reduces the direct
  penalty for discontinuities. It does not remove syntax cues.
* **Boundary** uses only those first four costs in every piece.
* **Pairs** scores the first piece in isolation. Score each later
  piece conditional only on the single preceding one. Reuse the
  first two pieces of the full runs after confirming causality.
* **PairsInside** applies the same four-ID exclusion to Pairs.

Use first-listed ties and sum in FP64 after computing individual
costs with FP32 cross entropy and BF16 network execution. Report
the original order, correct links, precedence, ties, first and
last. Include an exact-order chance check by ignoring context and
summing sorted unigram costs over each arrangement. Do not use
the report to select scoring rules. The scores measure original
order recovery. Other orders may be plausible.

## Qualification and decision

Reproduce F258's first 8,192 report predictions at 99.9% agreement
and mean absolute cost difference below .01 bits. Bind the verified
F359 and F258 models and records, reconstruct pieces from F348
and recount F359 Split for each panel. Confirm the 24 synthetic
correct paths, all ties, arithmetic, effects of changing later
words on early predictions and unchanged evaluation weights.
Use the first eight separate F348 pilot windows as a rehearsal.
Use 4090 inference, a 90-minute ceiling per stage and no training.

Primary screen at gap 16. Require Full to get at least 10% complete
orders, at least 30% of links, at least three points above Split
on exact order, and a positive paired 95% lower bound over Split.
This is the practical floor used to judge gap training in F366.
Also require 45% complete orders on touching pieces as a positive
control. If that control fails the comparison is inconclusive.
If a primary point is missed with a working control the result is
negative. If points pass but the interval touches zero the result
is inconclusive. Report all alternatives and the same comparison
on sentence openings as diagnostics. Use 5,000 F359 paired story
draws. Save raw costs, replay on the same device, and independently
check all selected paths, source permutations, rates and intervals
on CPU. Stop on nonfinite values or failed qualification.


## Setup repair before scoring

The planned 3090 failed to reproduce the dense reference within
tolerance. On 8,192 open IDs its top prediction matched 99.6582%
and mean cost differed by .01247 bits. Stop there on this device.
Use the original F258 device, the 4090, for both qualification and
measurement. The same checkpoint, numerical requirements, open
inputs, scoring, tests and time limits apply. Keep the failed check.
