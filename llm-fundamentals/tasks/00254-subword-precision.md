# F266 · What happens when the root is smaller in bytes?

Use the 4090 with the same numerical settings. Freeze the two trained [F263](../00263-subword-recursion/README.md)
models. Their 64-ID root has only two positions, yet it takes 1,024
bytes versus 128 bytes for all 64 uint16 IDs. Determine whether their
actual free decoders tolerate a *wire* smaller than the original text.
No checkpoint selection or fine-tuning.

## Matched rate and location

Keep the F263 stored clean root as the shared starting point in the
root-only intervention. Compare the FP16 reference with 8, 4, 2 and
1 bits per component, for a payload of 512, 256, 128 or 64 bytes.
Use zero-centered scalar rounding on unit vectors. Place the integer
bin centers uniformly from minus to plus 4, 2.75, 1.5 or 1 standard
units respectively. One unit is 1/16, the RMS of a unit vector of
dimension 256. Clip, round halfway up, pack adjacent components in
increasing bit order, use no per-example scales. After actual byte
serialization and lookup, renormalize each vector, round back to
FP16 and unroll as in F263. The one-bit case is exact sign. Count
only the original root and no original children.

For an edge-location check repeat from text with the chosen precision
on **all** edges going up and down. The same rounding applies to
both slots. For a separate reference, quantize the root and every
predicted child, keeping upward intermediate summaries clean. Compare
the resulting end-to-end accuracy with root only and all edges.
Each arm receives the same 2,048 F263 report inputs, in the same
batches. Record token accuracy, eight-ID leaves, entire 64-ID spans,
loss in bits, positions by depth, and gain over replacing the
serialized root with a half-panel donor. Count distinct payloads.

## Decision and verification

Require at least 90% token accuracy, at most five points below the
same FP16 reader, and at least a thirty-point drop under donor
replacement. Only the one-bit-per-component root fits strictly below
the source ID payload. Either arm passing this setting with only
root quantization satisfies the primary screen. Report the smallest
rate meeting the accuracy conditions for every edge policy. This
tests robustness of representations trained on higher precision.
If unsuccessful, learn with the same constraint before judging
capacity. Inspect the worst affected positions and examples.

Require a fresh replay of both original FP16 models on every report
input and the serialized roots, byte-perfect controlled bit patterns,
source removal and donor effects. Check byte counts against an
independent unpacker. Verify in a new process with no encoder caches.
Recount outputs, losses and decision independently. Stop on any
setup failure, change to greedy replay, nonfinite value or loss
discrepancy above 1e−5 bits. Require commands under 30 minutes.
