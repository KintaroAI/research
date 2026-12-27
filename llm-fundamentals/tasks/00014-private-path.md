# 00014 · How small can a private language path be?

**2026-12-27** · [F00027](../00027-private-path/README.md)

[F00025](../00025-two-paths/README.md) worked at a high storage cost. Can a small set of trainable
weights acquire stories while the same Transformer retains its original language skill?

## Design

Use the F00022 individual-unit checkpoint after Shakespeare. Freeze every parameter. At each linear
projection in all three blocks add two trainable factors of rank 2, 8 or 32. Start with an independent
normal input factor (standard deviation 0.02) and a zero output factor, unit multiplier. The resulting
branch must exactly match the old model before training. Leave the tied embedding, positions, biases
and norms frozen in these arms. Control with a full trainable copy using the same fresh optimizer.
Use identical F00022 training batches and probes, no Shakespeare updates. Restart AdamW with the
original 64-step warmup and 0.001 learning rate for all. Cost counts additional inference parameters.
No claims of low compute. Training is explicitly told when story training begins.

At steps 0, 1, 8, 32, 128, 512 and 2,048 record each branch's BPB separately. Stop on nonfinite
loss, changed frozen weights, or a branch over 3.0 story BPB at 512. Re-evaluate the surviving
endpoints on both orders at all F00025 scales with its exact same causal filter and no labels.
Keep the unmodified path available in all cases, including control.

## Selection

Prefer the smallest private branch with ≤10% additional parameters if all conditions hold.

- New branch story BPB within +0.15 of the fresh full-copy endpoint.
- At typical 512-byte visits in both orders, mixture Shakespeare within +0.03 of the old snapshot and
  mixture stories within +0.15 of the full-copy mixture on those same bytes.
- No training example replayed from the old phase, and the old branch retains its exact model hash.

Report trade-offs even on failure. The three ranks screen capacity on one seed. No tuning on this
probe. If it passes, test allocation without the known training boundary. Test cheaper storage
separately from the cost of scoring all candidates.
