# 00063 · Should two small count trees share one memory budget?

**2026-12-27** · [F00076](../00076-split-trees/README.md)

A pooled letter-count tree packed into 3,883,640 bytes in
[F00059](../00059-packed-branches/README.md) was a strong predictor.
[F00070](../00070-identical-endings/README.md) used 600 MiB of neural
weights to blend two snapshots using past errors. Can a few megabytes
buy the contextual benefit? Splitting also throws away evidence from
other passages. Compare at the same maximum **stored inference bytes**.

## Training

Use F00059's exact pooled tree and rebuild its bytes as a check. Train
on the same two normalized documents, S then G, once each. Use eight
preceding characters to predict the ninth. The start of each document
supplies eight characters of warmup for every arm. No windows span
documents. Only the evaluator and the diagnostic know the true source
labels. A split inside a document retains all eight-character histories.

- **Pooled** stores all its counts within F00059's original budget.
- **Detected** runs [F00071](../00071-persistent-change/README.md)'s
  frozen All detector on observed 128-target rows. The first tree gets
  every target through the confirming excerpt. The second gets all
  later targets. Compare the trigger trace to the F00071 archive. No
  relabeling of earlier examples. Stop if no confirmation occurs.
- **Exact** is a diagnostic with a supplied training boundary. It
  stores S and G separately. No source labels are supplied at test.

Use the same ranking and compact storage in all cases. Give both pairs
1,941,816 bytes per tree, reserving eight bytes for one probability.
This includes file headers and counts. Report actual sizes. The full
counts needed during construction, detector, temporary decoding space,
code and input context are outside the budget. No tree has access to
labels, examples or optimizer state after packing.

## Comparison

Reuse F00070's chronological open test passages in alternating blocks
of 256 characters, starting in each order. Give each tree exactly the
previous eight observed characters across switches. Charge the same
first eight characters as warmup. Each frozen pair combines probabilities
with F00070's causal prior. Update only after observing a target, with
switch probability 1/256 throughout. Include equal mixing for diagnosis.

For **both** starts require Detected to save 0.02 bits per character
over Pooled and to cost at most 0.02 extra on either source. Stop before
short visits on failure. If both pass, repeat at 32 characters and
report whether the same limits hold. Separately compare the 283
matched histories from F00070, with the same target construction and
equal weight per history per source. Report near-switch cost, both
trees alone, and the value of knowing the training split. These are
diagnostic. No tuning or further text for this pilot.

## Verification

Check exact stream and conflict identity, independent probability
updates, strict causality and byte counts. Independently decode packed
records and check the losses. Repeat from training excerpts, compare
every byte, score, decision and trace. Run on CPU only. This tests a
fixed two-document setup with known document starts, an alarm designed
on these open texts and repeated evaluation passages.
