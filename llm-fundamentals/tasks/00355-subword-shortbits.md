# F367 · Equal bytes across shorter and deeper messages

[F357](../00357-subword-bitdepth/README.md) tests two 128-ID
messages per 256 subwords at three or four bits. Can four 64-ID
messages recover more with the same number of bytes? Increasing
the number of messages reduces both expansion depth and bits per
component. This compares the two joint designs. It cannot assign
the effect to depth alone.

Run only if F357 finishes all three fits and misses its primary
criterion. Do not tune against individual errors. Keep the closed
exam sealed. Use the same 512 open report passages of 256 IDs.
As in F357, 448 bytes store 256 literal 14-bit IDs. Report F357's
actual lossless Huffman bytes including its table. Even a gain
over a lossy alternative would leave that comparison to beat.

## Matched starts and data

Use [F324 Random](../00324-subword-deepcopy/README.md) as in F357.
Transfer every applicable weight including the first three depth
rows. Omit the two unused rows. Run two independent 30,000-update
fits with the exact F357 ordered inputs, 32 groups of 64 IDs per
update. Draw eight starts of 256 training IDs each, seed 3571.
Replace eight distinct positions in every 64 with uniform draws,
seeds 3572 and 3573. Copy the altered text. Verify the full stream,
starts, substitution positions and values against F357.

Train at the following precision from the first step. Each trained
model is tested across both formats, with its own format primary.

* **Hybrid** uses [F280](../00280-subword-trits/README.md)'s interleaved
  one-bit and two-bit fields. Each 64-ID root has 512 components,
  96 bytes. Four roots cost 384 bytes as in F357 Three.
* **Two** uses [F270](../00270-subword-binary/README.md)'s four
  levels per coordinate at full strength throughout. Each root has
  128 bytes. The 512-byte total matches F357 Four. The original F270
  Two instead interpolated the quantizer in its first 10k updates.

Leave intermediate edges FP16. Use identity surrogate gradients
through rounding at the root. Use F263's mean of four read losses
plus half the mean of three direct child cosine errors to detached
targets. F357 adds one more term in each mean. Keep the same
four-layer Transformer. Reset AdamW with 1,000 linear warmup steps
to 0.00015 and cosine decay to a tenth, norm clip one. Use the same
BF16 Flash path on the 4090. No training during evaluation.

Run Hybrid, then Two. Record every update. Validate each at its own
precision at 0, 500, 2k, 5k, 10k, 20k and 30k on F357's 64 clean
validation rows, stride 1,536. Stop the study if both 5k and 10k
on either arm have under 50% recovery or less than 25 points over
wrong packets. Stop immediately for nonfinite values. Limit each
arm to 1,350 s and both together to 2,700 s. An incomplete pair is
inconclusive. Report any completed comparison separately.

## Decide

Primary comparison at each storage budget uses scores from actual
bytes. Count correct IDs in the same positions. Require **both**
matched comparisons to improve over F357 by at least two points
with positive lower 95% paired limits and at least 30 points over
unrelated packets. Resample 5,000 times by 256-ID passage, seed 3571.

Track separately whether Hybrid reaches 90% and Two 95%. Also
compare Hybrid to F280 Hybrid and [F319 Learned](../00319-subword-tight/README.md)
as measured in F357. Rewrite the same 512 passages with frozen F270
Two to price the new Two. Keep these historical comparisons distinct.
Training, initial weights and objectives vary. Use the four 64s as
one record throughout, reporting top 100 versus the rest, the first
appearance of each ID, bits per ID, exact 64s, 128s and 256s,
fresh FP16 precision sensitivity and swapping one half. Compare
actual payload bytes and model-file sizes. No next-token claim.

## Qualification

Bind source digests, reference scores and task inputs. Reproduce
F324 Random FP16 packets and choices, F280 on the F357 panel and
F270 Two on its own panel. Check all group alignments, vocabulary
subgroups, erased-source donor rotation, training-to-wire equality,
identity gradient, end-to-end gradients, optimizer reset and
zero and positive updates. Stop before fitting on any failed gate.
Replay terminal validation, all packets and choices in a fresh
process with independent cost error at most 1e−5. Recount draws,
bytes, scores, intervals and gates independently on CPU.
