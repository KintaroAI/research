# 00030 · Is keeping two predictors worth it?

**2026-12-27** · [F00043](../00043-one-or-two/README.md)

F00041 passed against a frozen pair and a pair receiving random updates. A
single predictor learning slowly could be adequate. Compare to the same
Transformer at the same rate with one forward and one optimizer.

## Controls

Reproduce F00041's 32 visits from the two F00034 endpoints. For each, continue
only the live network, which has seen all initial batches in two long blocks.
Include a stronger single-network control for each order, the single F00033
joint model which saw precisely the same per-source subsequences in alternation.
The joint baseline changes curriculum, so analyze it separately. Resume AdamW
state without a restart. No labeled training targets other than the next byte.
For every control, score each excerpt before the single 0.0001 update.
No replay, schedule inputs, second model or mixture in either control.
Use the same held-out data and evidence-free starting probabilities as F00041.
Reuse the verified Winner scores after checking their arrays and data hashes.

## Criteria

For a pair advantage require a reduction of at least 0.03 bits per byte
over **each** continued single model in both orders, and no penalty over 0.03
on either individual stream or any of the four final probes. Also inspect
the first 8 updates after changes, how each model starts and ends, and the
costs in model parameters, optimizers and learning steps. Any open test used
here has already appeared in development. Do not claim a storage-matched test.
Stop a control if at 512 it is worse than the frozen pair on both sources by
at least 0.25. Abort on state, input or scoring mismatch. No extra seeds.
