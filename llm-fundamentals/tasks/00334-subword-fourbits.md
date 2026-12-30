# F346 · Train through four bits at the 64-ID root

[F343](../00343-subword-breadth/README.md) recovered 91.68% of
256 subwords from two eight-bit 128s. Four four-bit 64s cost
the same 1,024 bytes but recovered 81.89%. They retrieved
2,051 distinct subwords at first occurrence versus 1,613.
Can the 64-ID writer learn to close the running-text gap while
keeping its broader vocabulary?

[F266](../00266-subword-precision/README.md) rounded frozen roots.
[F270](../00270-subword-binary/README.md) trained through one
and two bits, reaching 91.78% at two with a different start and
panel. [F280](../00280-subword-trits/README.md) used mixed and
ternary fields. [F319](../00319-subword-tight/README.md) used
a learned dictionary. The earlier subword studies do not appear
to include the matched four-bit training comparison below.

## Matched fits

Use [F324](../00324-subword-deepcopy/README.md)'s Plain checkpoint
for the primary pair. Repeat on its Random checkpoint as a secondary
pair. Keep all weights used up to 64, omitting the two unused depth
rows. Transfer the existing writer and reader, then reset AdamW.
Train only the four read depths through 64. No claim about 128 or
256 readback from those updated weights.

For each pair compare two continuation arms. Control keeps the
existing FP16 root during training. Four uses the exact F266
four-bit scalar map immediately at 64, with identity surrogate
gradient. On either arm all other edges keep FP16. Compare both
trained models through actual four-bit packets and separately
through their FP16 roots. Freeze all weights during measurement.

Use the same 24,000 ordered batches of eight F257 training passages
of 256 IDs, seed 3461. Reshape each into 32 independent groups of
64. Plain keeps that source unchanged. For both Random fits replace
eight distinct positions per group with uniform vocabulary IDs
as in F324, seeds 3462 and 3463 for positions and values. Copy
the altered IDs exactly. Within each pair only root quantization
changes. Differences between pairs mix pretraining and current
training material.

Use F263's mean of four text losses plus half the mean of three
direct child errors. Use the original BF16 Flash path, new fused
AdamW with norm clip one, 1,000-step warmup to 0.00015 and cosine
decay to 0.000015. Train Plain Four and Control first, then Random
Four and Control. At 0, 500, 2k, 5k, 10k, 16k and 24k measure
actual packet recovery on 64 clean 256-ID validation rows at stride
1,536. Stop a pair if either arm at both 5k and 10k has under
60% four-bit token accuracy or less than 30 points over wrong
messages. Stop immediately on nonfinite values. Allow 1,200 s per
fit and at most 3,900 s for all four fits together. A stopped pair
is inconclusive. Preserve the completed primary if the secondary
stops. No extension to two bits in this study.

## Qualify and decide

Use [F343's](00331-subword-breadth.md) 512 clean 256-ID report
passages and 2,048 constituent 64-ID groups. The F324 FP16 and F343
four-bit archives must replay exactly with both initial readers.
Require independent CPU packing, inverse, training-to-wire agreement,
identity gradient and gradients on both sides. Confirm truth erasure,
donor rotation, source schedule, four disjoint groups, exact paired
starts, empty optimizer moments and zero and positive updates. Stop
on any failed prerequisite. The closed exam stays sealed.

Primary success requires Plain Four at four bits to beat **both**
the measured F343 Plain eight-bit pair (91.68%, compare unrounded)
and the matched Plain Control at four bits. Require positive lower
95% bounds against both, a two-point gain over the matched control
and 30 points over unrelated packets. Use 5,000 paired resamples
of entire 256-ID passages with seed 3461. Apply the same criteria
to Random separately against the same eight-bit reference.

Also report the 3,930 first occurrences, top 100 versus remaining
IDs, exact 64-ID groups, intact 256-ID passages, bits per ID,
precision sensitivity and old writer compatibility on the original
four-bit packets. Track vocabulary and whole-passage outcomes even
if the token gate passes. The four-bit option transfers eight vector
slots versus four at eight bits. Packed literal text costs 448 bytes.

Require fresh-process replay of weights, endpoint validation,
packet bytes and predictions, independent cost reduction within
1e-5, and CPU reconstruction of the stream, byte codes, scores,
paired bounds and decisions.
