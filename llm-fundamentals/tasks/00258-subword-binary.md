# F270 · Can learning through a compact root restore detail?

[F263](../00263-subword-recursion/README.md) Mean recovers 98.28%
of subwords from two FP16 vectors. Rounding once after training in
[F266](../00266-subword-precision/README.md) left 10.05% correct with
one bit per component. Keep the Transformer, the child edges and
the input examples identical. Change the precision of the two root
vectors during learning. This experiment concerns the stored root
after discarding children. It does not measure a whole index.

## Arms

Start all runs from the identical Mean weights with new optimizers.
Let the root be the 512 ordered FP16 components from F263. Compare
three ways to feed a 64-ID root to the existing free reader.

1. **Sign**. Immediately replace every component by ±1/16 according
   to its sign, with zero mapped up. The resulting 512 bits occupy
   64 bytes, half the storage of the original 64 uint16 subwords.
2. **Ramp**. Move linearly from the original components to the same
   hard sign target during updates 1 through 10,000. Use the hard
   target alone thereafter. Evaluate fully discretely at every check.
3. **Two**. Use Ramp's schedule with F266's two-bit rounding, four
   symmetric bins, normalized independently for each vector and
   rounded through FP16. This has the original ID payload of 128 bytes.

Use the identity straight-through derivative to the unrounded root.
Propagate text and child losses through the entire tree as in F263.
Measure original-style unconstrained recovery on the final model for
diagnosis. No unquantized information may reach the primary decoder
at test time. Store real packed bytes with no scales. Reuse the F266
wire format and check against independent encoders and decoders.

## Training and controls

Use 40,000 updates per arm, 32 contiguous 64-ID blocks per update,
the same random starts from F257 train with replacement (seed 2701).
AdamW per F263, 1,000 linear warmup steps, peak 0.00015 and cosine
decay to a tenth. Use PCI device 1, RTX 4090. Track 0, 500, 2k, 5k,
10k, 15k, 20k, 30k and 40k on the same 256 validation blocks as
F263. Stop for nonfinite training values or a failed prerequisite.
Stop an arm at 20k if both 15k and 20k validation have under ten
points of improvement over donor, or under 85% clean leaf accuracy.
No checkpoint selection. Allow up to 85 minutes per command.

Reproduce both F266 rates from the original weights. Check that
annealing reaches exactly the deployed format, packets round-trip
and changing a donor replaces only the intended input. Require
nonzero root-only gradient through merge, leaf writer and reader.
Test fresh moments and zero and positive rates. Show that saving
and reloading without text produces the same choices including
swapped donors. Use a fresh process and independent CPU audit to
replay scores and decisions, allowing 1e−5 bits in costs.

## Decision

Use all 2,048 fixed F263 report blocks. Measure token accuracy, mean
cross-entropy, eight-token and full-span exactness, position effects,
intact and donor performance, unique packets, per-bit usage and
marginal entropies. Count the two halves separately by replacing one
slot at a time. Show a paired 95% interval for Ramp minus Sign on
whole 64-ID rows using 5,000 resamples with seed 2701. Separately
report the improvement over F266 and the cost of removing precision.

Keep F266's strict target of at least 90% token accuracy, within
five points of the original F263 Mean full-precision reference and
at least 30 points above donor. At least one **64-byte** arm has
to qualify. An improvement of 20 points over its own F266 starting
value with 30 points over donor is reason to study the bottleneck
further even if the main target fails. Report all arms, including
poor exact recovery. A single seed cannot establish repeatability.
