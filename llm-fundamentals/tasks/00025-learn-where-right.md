# 00025 · Keep both and let the winner learn

**2026-12-27** · [F00038](../00038-learn-where-right/README.md)

In F00037 even perfectly timed replacement lost the returning skill. Can we keep both
copies alive without storing a history? Use exactly the same checkpoints, training
examples and four continuations as F00037. Keep its probability filter for prediction.

## One change from Keep

Both models predict all targets. After observing a batch, update only the model
that assigned higher total likelihood to the observed bytes. Break exact ties for
the original live learner. Freeze the other parameters and its optimizer time for
that step. The live learner keeps its old optimizer. The saved moving average starts
its own AdamW and its own standard 64-update warm-up if first recruited. That copy
never had optimizer state. No other networks, replay, alarm or slot replacement.

Report both the causal mixture and individual prediction losses before updates.
Charge one optimizer update per batch and disclose the memory and compute costs.
Compute who got the updates on each visit and how often the selection changed.
The decision can use the actual target for learning only. The prediction mixture
must use only earlier observed targets. No source ID reaches either decision.

## Decision

Compare to Keep on the full F00037 schedule, using its two return directions and
continuing controls. Reconstruct prior state and confirm the 173-update prefixes
against F00037 if the same model keeps winning. Require in each order

* At least 0.03 bits per byte saved over both return visits combined.
* No more than 0.03 BPB worse on either visit's first eight updates.
* At each return endpoint, on each separate held-out probe, at most 0.03 BPB
  above Keep. Report the separate models alongside the pair.
* No greater than 0.03 BPB extra on an uninterrupted continuation overall.

Abort on model, optimizer, corpus or schedule mismatch. Verify training by a fresh
rerun. If it passes, test whether this holds for shorter observations, many returns
and a second seed. A failure under shorter observations is a reason to aggregate
evidence before deciding which model learns.
