# F172 · Is Cycle256 faster than a similar-quality Dense model?

**29 December 2026** · [F167](00155-channel-budget.md) · [F169](00157-channel-groups.md) · [F171](00159-channel-latency.md)

After seeing F171 cached results on Dense 512 and grouped readers,
we still lack the most informative speed control for Cycle256.
Dense 768 has 28.52M weights against 25.73M for Cycle256 2,048
and predicts slightly better on both starts. Time the exact same
two operations as F171 using both training starts for these two
models, and Dense 512 and Dense 1,024 for scale. No previous
cached timings on Dense 768 or 1,024 informed this choice. All
eight checkpoints trained on the 4090 with ordinary full context.

## Frozen protocol

Use the F171 harness and same device. Rebuild and qualify each
checkpoint after verifying the F167, F168 and F169 identity chain.
Check both complete forwards, KV bytes, poison, changed prefixes,
erased values, and probability and graph errors against the same
F171 admission limits on both validation rows. Run F171 CPU double
checks and check these specific model types on short CPU fixtures.
Stop on any failed gate. No closed tasks, sampling or learning.

Eight rounds rotating the eight readers once per round. As in F171,
12 graph warmups per operation and five groups of 32 replays for
each round, condition and operation. Use the first 511 validation
bytes for prefill and byte 512 for the one cached step. Record
replay means in milliseconds. Compare round medians of the two
models within start. Check the raw results independently.
Stop after two minutes of measurement. Start setup only if at
least four minutes remain.

## Decision

Use the same practical test as F171 with seven of eight required.
Require at least 1.10× median speed for Cycle256 over Dense 768 in
cached decoding and wins in at least seven rounds on both starts.
Apply the reciprocal rule to identify a slowdown. Otherwise call
the result unresolved. Prefill and the other widths are descriptive.
These tests concern fixed-shape throughput at batch one, with no
host sampling. A close loss match is specific to 20k updates.
