# F357 · A pair of 128-ID messages below the packed byte count

[F343](../00343-subword-breadth/README.md) read 91.68% of 256 IDs
from two 128s at eight bits per component, costing 1,024 bytes.
Three bits instead would cost 384 bytes versus 448 for the packed
text. Can we reach 90% on fresh writes through this smaller channel?
A good copy rate alone cannot establish useful prediction or a storage
benefit against actual lossless compression.

## Matched training

Start all three arms from [F324 Random](../00324-subword-deepcopy/README.md).
Keep the four learned merge depths through 128 and omit the unused
256-ID depth row. Train the same text and auxiliary losses at every
remaining level. Use the mean of five text losses plus half the mean
of four immediate child cosine errors to detached targets. Use the
same four-layer Transformer at all depths. Keep every intermediate
transmission FP16.

* Three trains through the three-bit 128-ID root from the first step.
* Control keeps an FP16 root during training.
* Four trains with four bits at the same root.

Use [F266](../00266-subword-precision/README.md)'s uniform scalar
quantizer at four bits. At three bits use the midpoint of F266's
two- and four-bit clipping ranges, ±2.125/16. Round to nearest of
eight bin centers including the endpoints with ties upward. Normalize
the two recovered vectors separately and transmit at FP16. Use an
identity surrogate gradient as in [F346](00334-subword-fourbits.md).
Measure **all three** fits at three bits, four bits and FP16 using
actual byte strings, without training during evaluation.

Use 30,000 batches of eight natural F257 starts of 256 subwords each,
seed 3571. Group as sixteen 128s in source order. Replace eight distinct
positions per 64 IDs with uniform vocabulary draws using seeds 3572
and 3573 for positions and values. The altered text is the exact
target. Start with empty AdamW moments and use the same learning
rate schedule in all arms, 1,000 steps of linear warmup to 0.00015
and cosine decay to one tenth, clip gradient norm at one. Use BF16
Flash attention on the 4090.

Run Three, Control, Four. Record all updates and validate on the 64
clean F324 validation rows at 0, 500, 2k, 5k, 10k, 20k, 30k using
the three-bit readout. Stop an arm if both 5k and 10k fall below
50% or both show less than 25 points over unrelated packets. Stop
immediately for nonfinite loss. Allow up to 1,600 seconds per fit and
4,800 seconds for the series. An incomplete primary pair is inconclusive.
Report any missing secondary fit separately. Keep the closed exam sealed.

## Compare identical 256-ID records

Use F324's 512 open report passages, stride 3,072. For each writer
discard everything except the chosen payload. Measure correct IDs,
first occurrences, top 100 versus the rest, exact 64-, 128- and
256-ID spans, decoder bits, and donor replacement. Test
[F280 Hybrid](../00280-subword-trits/README.md) and
[F319 Learned](../00319-subword-tight/README.md) on these same
positions. Each stores four 96-byte roots. Their training and
architecture differ, so keep them as descriptive references.

**Primary** · At three bits require Three to recover at least 90%
of all positions, beat Control with a positive lower 95% paired bound,
and lose at least 30 points on unrelated packets. Use 5,000 paired
resamples of whole 256-ID passages, seed 3571. Report effects against
both historical formats. Evaluate the separate four-bit comparison,
exactness and vocabulary regardless of outcome. Use a separate study
for a frozen next-token reader.

## Storage accounting

Count serialized bytes including any scale, length or other side data.
Each three-bit root has 512 components packed into 192 bytes without
per-record metadata. Its pair has a fixed format and length, just like
the literal 14-bit records. Record the model-file sizes separately and
include them in total cost over this panel.

Also encode each 256-ID record losslessly with a canonical Huffman
code from training unigrams, one shared code length byte per vocabulary
ID, padding each record to whole bytes. Compare zlib with fixed strategy
on the 512-byte little-endian uint16 input with a fresh stream per
passage. Charge the wrapper and checksum plus a two-byte record length
for each variable record in both methods. Report actual byte counts
including the shared codebook and verify exact decompression. All methods
share the same tokenizer. Distinguish stored payload, reader slot count,
model cost and loss of detail.

## Verification

Require both the F324 FP16 and F343 four-bit 128-ID archived packets
and choices to replay. Require the original F280 choices and at least
99% agreement for F319, originally on a different GPU. Check distinct
passages, subgroups, group order, erased-source donor controls,
independent packing and inverse, exact forward, identity gradient,
training gradients and reset optimizer behavior. Stop on any failed
prerequisite. Reproduce terminal validation, all measured packets,
choices and costs from the saved weights in a fresh process. Require
an independent bits reduction within 1e-5, CPU reconstruction of
schedules, packets, scores, intervals and decisions.
