# F484 · What is the shortest usable message inside the tree?

[F477](../00477-subword-edgewidth/README.md) found that two
children each sending 28 FP16 values let a parent approach
direct compression of two 48-ID spans. Hard signs alone
lost about .02 bits per predicted subword. Test fixed-width
coding of these frozen messages. Preserve the 28 hard bits
delivered to the recipient. No calibration, new fitting
or closed exam.

## Transmission

Freeze F477 Soft28, its matched Latest and Broken,
Bit112, Direct and the two matched Direct controls. Also
reuse the original F463 JointBit on the recent 48.
Apply the same coding to both children and each Soft28
practice control. Latest duplicates the recent span in
the merge. Broken trained with the older message displaced
by half a batch, then sees the correct pair at evaluation.
Use the same older-only displacement at test for the
correctly trained model under each code, and for Direct.

For b in 8, 6, 4, 3, 2 and 1, set `m = 2 ** (b - 1)`.
For example, four bits give eight distinct magnitudes.
Send a sign bit (one for values at least zero) and
the integer min(m − 1, floor(m times absolute value)) on
the remaining bits. Restore each magnitude at the bin
midpoint, (integer + .5) / m. Preserve the sign, including
the nonnegative convention at zero. One bit restores
magnitudes of .5. Also repeat the F477 sign-only control
with magnitudes of one. Do not choose levels from any data.

Transmit chronological child order, coordinate order,
most significant bit first, then reparse exactly 7b bytes
per pair before every merge. The two children together
occupy 56, 42, 28, 21, 14 or 7 bytes. No count, offsets,
scale factor or calibration table. Use one fixed format
per file. Assign no width per example. Charge 112 bytes for
the unrounded pair. The final packet adds 28 bytes for its
28-bit hard root and 14 literal IDs of 14 bits each. The
receiver reads two decoded positions then those 14 literals.
Test bit flips at the output, magnitude effects via the two
one-bit controls, and prediction cost.

## Panels and metrics

Use the exact F469 panels of 8,192 F348 passages and 8,192
shard 44 passages. Add 8,192 new open stories from shard
40, which earlier work could have examined for other
questions. Use F469's sampling with PCG64 seed 4841.
Exclude canonical duplicates of F257 source documents
and shards 42, 43 and 44. Exclude short stories, choose
one uniform interior 214-ID span per story and discard
blank-line crossings. Remove repeated first 192 or final
24 IDs. Shuffle a reserve of 9,216. Drop exact F257 train
matches on any 48-ID leaf or the last 24 IDs. Take the
first 8,192 survivors. Only the last 118 IDs enter the
comparison. Never consult reserved shard 01.

Score eight immediate subwords in bits before revealing
each answer. Reuse F469's Old and New masks at depth one.
Old requires the target in the older 48 IDs and nowhere
in the newer 62, containing at least one ASCII letter and
appearing at most 400,000 times in training. New excludes
the entire 110-ID source. Both exclude the older donor
span and previous answers. Donors are half a panel away.
Use 5,000 bootstrap draws of whole story pairs with seed
4694 as in F477. Report panels separately.

## Gates

Use a descending fixed sequence, starting at 8 and proceeding
through 6, 4, 3, 2 and 1. The shortest verified precision is
the last consecutive width passing all requirements in all
three panels. Test all widths, label results below the
first miss exploratory. The primary target is four or fewer
bits per coordinate, equaling or improving on Bit112 storage.

For each width require savings of at least .02 over Raw16,
.01 over Original, older-only displacement at that width,
and Latest and Broken at both the same width and full
precision. Require .10 on Old over both Latest controls
and displacement. All lower paired 95% bounds must be
positive. Require the paired upper 95% cost penalty strictly
below .005 against full Soft28 and .01 against Direct.
Use the same tests for the magnitude-one sign diagnostic
outside the width sequence. A point miss is negative and
a bound-only miss inconclusive. No secondary comparison
can rescue the primary.

Report cost relative to Bit112 and the six-bit-count 28-byte
Huffman suffix. Claim an improvement over Bit112 at equal
child storage only if width four saves .005 against it in
all three panels with positive lower bounds. Also report
changes on New, mean differences in root bits, first-target
costs and full-precision Soft28 and Direct against their own
Latest and Broken controls.

## Prerequisites

Bind all terminal artifacts and verify hard packet and cost
identity for full Soft28, its controls, Direct, its controls,
Bit112, signs and Huffman on both F469 panels. Require
F469 raw older evidence with positive lower bounds on all
three panels. At least .02 over 62 literals overall and
.20 over 62 literals and older displacement on at least 200
Old targets per panel. Require Soft28 and Direct to retain
their F477 matched-utility gates on all panels, including
.01 over each of their own controls and displacement, .10
on Old over Latest and displacement, .01 over Original and
.02 over Raw16 with positive lower bounds.

Test exact bytes, input isolation, first-target causality,
mask counts, donor involutions and decisions. Require clean
weights before and after. Stop and requalify on failed setup.
Run a fresh terminal replay and an independent CPU audit of
panel exposure, packed fields, costs, intervals and decisions.
No optimizer updates.
