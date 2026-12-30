# F302 · Does protecting words preserve who gave what to whom?

Use the completed writers from [F296](../00296-subword-prevention/README.md)
to separate recovery of explicit words from access through a learned
role comparison. Test Uniform first, with Freeze as a separate
secondary comparison. No new writer training or hyperparameter search.
Only the existing supervised ridge readouts may be fitted. Use open
panels throughout. Keep the closed exam sealed.

## Why both checks matter

On [F285](../00285-subword-handoff/README.md) the F263 Mean reader
recovered all three arguments from just 15.07% of complete passages,
although 85.06% of event tokens were correct. The
[F297](../00297-subword-roleprobe/README.md) factored comparison
identified the correct handoff from 97.00% of isolated events but only
68.97% of full passages, falling to 50.23% at unseen locations.
[F300](../00300-subword-unfold/README.md) expanded each passage root
into four children before scoring. That gave 68.46% overall, 68.49%
at held locations, 79.82% forward and 57.10% backward. Keeping all
four true children gave 86.04%. Better copying could improve the
regenerated child, change the readout geometry or leave search
unchanged. Distinguish these outcomes.

## Matched frozen endpoints

Use F263 Mean as Reference, then F296 Uniform and Freeze, all on
the 4090. Use their recorded endpoints without selection. F296
started from the same F259 weights and schedule as F263. Uniform
replaced one of 64 training tokens with a uniform draw as both input
and target. Freeze suppressed updates of the tied text rows before
clipping on ordinary text. A failed F296 copying screen does not
remove an arm. If a fit stopped before 30,000 steps report its
endpoint descriptively and call that comparison inconclusive.

Reuse every F285 main-gallery query Q, passage P and isolated event E,
with 768, 3,072 and 1,536 unique texts respectively. Use the exact
F297 archive of 17,920 other strings for readout fitting. Preserve all
eight held-actor folds. Remove both tested actors, leaving 84 pairs,
2,688 Q and 5,376 each P and E. Fit nouns are disjoint. P fitting
uses locations 1 and 3 only. Locations 2 and 4 were absent from
passage fitting. The underlying 16-token event and familiar grammar
can recur. Held actors are withheld from the probe fit only.

For each writer independently, send Q, P and E and the three matching
fit banks with the original 32-row calls, BF16 Flash and ordered FP16
message edges. **Stored** must re-send the reshaped 16-ID passages
in 32-row batches like F300. Internal groups of 128 can differ bitwise.
Check the stored event against E for all 3,072 passages. Erase inputs
before opening each saved root. Each root occupies 1,024 bytes.

## Two ordinary outcomes

1. **Passage arguments**. Decode all 64 IDs from the root. Apply
   the F285 parser at the known event offset for measurement only.
   Both roles and the noun must match exactly with a legal verb and
   preposition. An invalid event is a failure. Use every one of the
   3,072 distinct P rows, including broken decodes. Count fixes and
   new damage versus Reference. Also report verb and preposition
   validity, ordered role accuracy ignoring the noun, each actor's
   name copied at its true slot, noun-slot accuracy, invalidity,
   exact event and token rates. Give corresponding Q and E checks.
   Show F296's existing 32 synthetic marker hits per name for
   F259, Reference and both endpoints. The F292 eligibility list
   excluded some of these names. Label marker counts as diagnostics.
2. **Expanded**. Reuse F297's fit-only centering, RMS scale,
   regularization 0.01/d and factored mention-by-predicted-polarity
   compatibility separately for each writer and each field. With
   its Q probe and E probe, score all four 16-ID children regenerated
   from a single P root. Sum the four scores before comparing the
   two possible directions of transfer. This is the F300 mean with
   margins scaled by four before applying the 1e−9 tie tolerance.
   Keep both search directions independent. Use all 1,536 galleries,
   four sources per direction, 12,288 decisions with reuse and
   half credit on ties. No locations, names, raw text, grammar
   labels, decoded fields or extra query may enter this score.
   Also report correct address times intact arguments at that
   destination, against uniform retrieval of the same readable
   packets. Forward opens P and backward opens Q.

Use the same eight F297 balanced damaged fits in every case. Report
F300's other six views. Direct fits on P. Transfer applies E's probe
directly to P. Isolated uses the original E. Stored uses four true
children at 4,096 bytes. Retyped opens P to tokens then re-encodes
four children. Located is given the correct predicted child index.
For Expanded and Isolated also apply the unchanged F297 F263 probe
on **both sides**, including means, scales and coefficients for the
same held fold. This diagnostic measures transfer across writer
coordinates. A need to refit can reflect a coordinate change.

## What happens with two queries?

Keep this **gallery-assisted** diagnostic out of ordinary retrieval
and all pass conditions. For each gallery and each object, take the
same two queries and two passages differing only by actor reversal.
This supplies the grouping and promises a one-to-one assignment.
Score the two possible assignments from their 2 by 2 compatibility
matrix S. Orient rows and columns by true role only for scoring.
Average the four signed, unthresholded margins, two forward and
two backward. The result equals

    (S00 + S11 − S01 − S10) / 2.

Count one decision per object per gallery, 3,072 decisions with reuse.
Keep the same tie rule. Show this for each comparison and its damaged
fits. An additive row bias or column bias cancels. Identical Stored
backgrounds therefore cancel in both directions. Verify the resulting
Stored and Isolated assignment credits agree, and verify their
ordinary forward agreement. A changed event can perturb regenerated
backgrounds. Compare Expanded with Located even in the assisted
setting. This procedure uses the reversed query as well as both
candidates. A gain here cannot count as single-query performance.

## Decision

For each endpoint compare to Reference on paired rows. Require
both ordinary gains below. Uniform alone sets the primary verdict.

* At least 10 percentage points more intact P arguments. This uses
  F296's ten-point exact-span tolerance as a substantial improvement
  on the low F285 baseline.
* At least five points more Expanded credit, the margin used in F297
  and F300 for a material distinction from damaged controls. Both
  directions, both mention-order strata and pooled positions 2 and 4
  must each exceed 50%. Also beat the best of eight corresponding
  damaged fits by at least five points.

Require a positive 95% paired lower bound for each gain. If both
point screens clear but a lower bound does not, call the result
inconclusive. Otherwise a missed point screen is negative. Report
separate checks for text and role gains, including partial successes.
Report F300's original absolute screen and paired contrasts separately.
An improvement over Reference can still fall short of 80% overall or
75% in every F300 subgroup.

Use F285's 5,000 paired resamples of entire noun rows crossed with
entire actor pairs, seed 2851, carrying all grammars and positions
and keeping fits fixed. For P arguments check uniform multiplicity
when mapping distinct rows back to galleries. Show all position,
actor and order splits for ordinary Expanded, paired gains and
the joint endpoint. Intervals reflect this particular open panel,
not independent training replicates. These interventions also
change context exposure or clipping. There is one training seed.
A successful result neither identifies a causal mediator nor shows
general relation understanding on new constructions.

## Admission and verification

Check source, code, setup, weight, panel, damaged-fit and F300
archive hashes. Reproduce the F263 fit packets, F285 test packets,
F297 held coefficients and F300 raw child bytes, readbacks and
ordinary credits. Require the exact F285 parser on raw events,
reversed roles, changed nouns and damaged verb or preposition.
Verify ordered packet replay, source erasure, donor replacement,
held-fold isolation and the synthetic F297 readout controls.
Check gallery assignment using perfect, inverted, tied and biased
tables with row and column permutations. Check the decision limits
with planted boundary cases before scoring the new arms.

Save input and decoded packets, fit fingerprints, both directional
margins and votes, assisted votes, field correctness and decision
components. Require fresh-process byte and score replay and
independent CPU verification using the F297 dual equations. Stop
on failed controls, changed eligibility, nonfinite scores, archive
disagreement or any command over 40 minutes. An invalid setup is a
blocker. Do not infer that a writer failed from a broken readout.
