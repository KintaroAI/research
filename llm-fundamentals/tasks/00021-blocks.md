# 00021 · When is keeping the old snapshot worth it?

**2026-12-27** · [F00034](../00034-blocks/README.md)

[F00033](../00033-matched-writing/README.md) favored the joint model on both pairs during long
visits. That model could learn from both texts alternately. With a sequential curriculum,
is there enough interference to justify a second copy? Does the answer depend on the pair?

## Change only the order

Use S for normalized Shakespeare, G and H for normalized stories tagged GPT-4 and GPT-3.5.
Start from each specialist at update 2,048. Restore all AdamW moments and feed the other source
for its 2,048 updates, in the same order as F00033. Test S→G, G→S, G→H and H→G. All arms have the
same initial weights and the same 4,096 training batches as their alternating reference, with
the two sources now in blocks. No old examples after the switch. Frozen checks at 0, 1, 8, 32,
128, 512, 1,024 and 2,048 new updates. Stop an arm if its new-source score exceeds 4.5 bits per
byte (BPB) at 512 or if the run is nonfinite. Verify initial probes, weights, updates and order.

At the end, on both mixed streams per starting order from F00033, score:

- the shared model that saw alternating updates, using its cached predictions
- the final model after the sequential curriculum
- the initial and final snapshots combined by fixed halves or the fixed causal filter from
  F00025. This diagnostic takes the exact snapshot at the known training boundary. Evaluation
  does not know the source, the visit lengths, or when a change occurs.
- picking the corresponding snapshot directly from source, as a diagnostic
- two independent specialists with the same filter, from F00033

## Decisions

Record old-source degradation, new-source learning and actual mixture cost separately.
Use typical 512-byte visits as primary and 64 as a stress test. Keep an extra snapshot
for this direction if the causal filter improves the older source by ≥0.10 BPB, costs
≤0.03 BPB on the newer source and improves overall by ≥0.03 BPB against the single final
model in both 512-byte orders. Report if it still trails alternating training by over
0.03 overall. A pass in just one direction should be described as directional. A second
snapshot still doubles the inference work. No automatic branch creation claim.
