# F280 · Can 64 subwords survive a root smaller than tightly packed IDs?

[F270](../00270-subword-binary/README.md) compared a 64-byte sign root and a 128-byte two-bit root. A 10,000-entry text vocabulary fits in 14 bits per ID, so 64 fixed-width IDs need just 112 bytes. Test two intermediate rates. Start each arm from [F263 Mean](../00263-subword-recursion/README.md). Keep the existing FP16 child edges. Store only the compact root for primary decoding. No per-message scales, residuals, source or denser fallback enter that path.

## Two hard channels

Use both policies from the **first update through 40,000**. Each sees the same two ordered 256-component FP16 root vectors. Let u = 16 times each component. Round threshold ties to the upper bin. After mapping to levels, normalize each whole slot to unit norm in FP32 and round through FP16. Preserve an all-zero slot as zero without consulting any other message. Such slots cannot occur for a normalized input, so test that edge case synthetically and check actual writes.

* **Trit · 103 bytes.** Use thresholds −0.60 and +0.60 for levels −1, 0, +1 encoded as digits 0, 1, 2. Pack five consecutive ternary digits per byte, low place first across both slots. Pad three absent high digits in the final byte with zeros. Reject bytes ≥243 and a final byte ≥9. The two slots share a byte, so swap whole decoded digit fields and repack for the interventions.
* **Hybrid · 96 bytes.** Use one sign bit for each even component index and the F270 two-bit bins for each odd index within a slot. Sign levels are −2, +2. Two-bit levels are −3, −1, +1, +3 with thresholds −1, 0, 1. Their common scale cancels in normalization. Pack each adjacent pair as three low-first bits, sign then the two-bit index, with 48 bytes per slot.

Keep the identity straight-through derivative at the root and F263's text and child losses. Change only the root representation. No annealing or checkpoint selection. Record unconstrained FP16 readback of the terminal model separately as a diagnostic. This measures root storage when children are discarded, excluding the model, temporary activations and index overhead.

## Controls and training

Use the F270 4090 recipe, exact same F257 starts (seed 2701), 32 contiguous 64-ID blocks per update, fresh AdamW, 1,000-step warmup, peak 0.00015, cosine to a tenth, clip one. Log F270's 256 validation rows at 0, 500, 2k, 5k, 10k, 15k, 20k, 30k and 40k. Measure both new policies on the unchanged F263 checkpoint and after training on the same 2,048 report blocks. Compare archived F270 Sign and Two on those rows. Sign matches the immediate hard schedule. Two also differs in using a 10k interpolation, so that rate comparison mixes two changes.

Before fitting reproduce F263's FP16 root and exact predictions. Check the F270 terminal files, seeds and rates. Verify all thresholds, padding, valid byte values, zero slots and the slot boundary against a separate CPU implementation. Require hard training values to match decoding the corresponding wire. Exercise donor replacement, individual slots and source erasure. Verify the identity surrogate and nonzero root-only gradients to every writing height and expansion. Check fresh moments and zero and positive learning rates on disposable copies.

## Decision

A trained arm passes at **under 112 bytes** with at least 90% subword accuracy, at most five percentage points below the original F263 Mean reference and at least 30 points above its own half-panel donor. Success requires at least one passing arm. Report both. Show paired token accuracy differences against the corresponding frozen policy, Sign and Two and between trained arms. Use 5,000 resamples of whole 64-ID blocks with F270 seed 2701. Report cross-entropy in bits, exact 8-ID and 64-ID recovery, positions, donor and slot interventions, leaf quality, unique packets, symbol occupancy and marginal entropies. Use actual stored byte counts.

Use only the open splits. Stop on nonfinite values, invalid packets, mismatched prerequisites, failed controls, reload disagreement or a command exceeding 85 minutes. Reproduce frozen and terminal wires and greedy results in a fresh process with independent CPU unpacking, cost tolerance 1e−5 bits. Recount scores, paired effects, schedule and decision on CPU. One seed and reused report examples limit inference.
