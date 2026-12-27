# 00024 · Spend one memory slot twice

**2026-12-27** · [F00037](../00037-second-visit/README.md)

[F00036](../00036-average-on-alarm/README.md) kept a slow copy of the first skill while
the live model learned a second skill. Does the same rule work when the first skill
returns and then the second returns too?

## Matched continuations

Load the [F00034](../00034-blocks/README.md) S → G and G → S endpoints, including
AdamW. Keep each F00036 adjusted alarm copy. Use the same continuing permutations of
128-byte excerpts and 16 excerpts per update. Each direction gets 173 further updates
on the current source to warm a fresh 32-update moving average starting at the live
weights. Follow with 257 updates on the first source and 317 on the second. Compare
an uninterrupted continuation of 747 updates on the second source as a control.
Every arm reads the same batches. No buffer of prior examples or labels for prediction.

## One decision

Keep one frozen memory available to the predictor alongside the same live learner.
Either keep the original copy forever, or replace it with the current moving average
after each adjusted alarm. Start a fresh 132-reading window after a write. No resets
at actual switches. Include the live learner alone. For a timing check only, a
privileged alternative replaces its copy with the average immediately before each
return. All pair forecasts keep their own causal filter through the whole continuation,
including writes. The current target never determines its own prediction.

Report pre-update bits per byte over each return, including the first eight updates.
Check both fixed held-out sources before and after each return and at 8 and 128 updates.
In each separate probe start with neutral probability. The gate is deliberately strict.

* No writes in controls. Exactly one write per return, within its first eight updates.
* On return two, save at least 0.03 BPB in the first eight updates compared with
  keeping the first copy indefinitely. Across both returns together, do no worse
  than keeping it. Require both in each direction.
* On every held-out source at the end of each return, cost at most 0.03 BPB compared
  with replacing at the true switch.

Stop on a mismatch with the archived weights, optimizer step, corpus or prior alarms.
If replacement sacrifices a returning skill, consider routing which model learns.
