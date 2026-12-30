# F274 · Protect the leaf codec during discrete recursion

[F272](../00272-subword-categorical/README.md) began with G4 at
93.80% validation subwords. By 2,000 joint updates even a leaf
recovered only 14.31%. Test whether the parent can learn if the
representation it is meant to preserve stays fixed.

## One change

Keep the whole F264 terminal codec and its 4,096-row grouped
dictionary frozen. Use a private trainable copy of the same four
attention blocks and their final normalization for composing and
expanding at all three upper levels. Keep the token and code tables
fixed in both, including the request rows. Train the level and
expansion embeddings as in F272. Allow gradients through the frozen
text reader to its input. Do not change the 12-byte channel,
constraints, data order, child targets, auxiliary losses, optimizer,
validation schedule or terminal decision. There is a capacity cost
to preserving an extra copy. Report trainable and resident counts.

Use [F264](../00264-subword-rate/README.md) G4 and initialize the
new parameters in precisely the same order as F272. Run from
scratch on the same 3090. F272's zero-update messages, predictions
and losses must agree before comparison. At 500, 2k, 5k and 10k
compare to the matching training checkpoints from F272. Require
identical leaf codes to the frozen baseline on all report blocks,
and identical clean predictions, at termination. Track upper-level
accuracy and collapse with both direct and transitive child scores.

## Decision and stopping

Reuse the [F272 criteria](../tasks/00260-subword-categorical.md),
including the two same-rate controls, without changing any thresholds.
Stop at 10k on the same joint 5k and 10k validation rule or after
30k updates. Report the 10k acquisition of upper-level recovery
separately from the leaf performance that is guaranteed by design.
Include the one-step and long-descent symbol recovery, whole packet
recovery and per-field usage. An accurate leaf alone is no success.

Bind the initial state to the original F272 run and F264. Verify
that every protected parameter is untouched, gradients reach all
upper levels through the actual packed channel's straight-through
surrogate, and first and last updates are finite. Test exact CPU
unpacking in a fresh process. Check all outputs and choices, costs
within 1e−5 bits and independently recount the decision. Block on
any disagreement, damaged control, nonfinite training result or
command above 80 minutes. As in F272 only use the open data.
