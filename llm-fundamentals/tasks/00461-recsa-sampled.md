# F473 · Time sampled words on a growing tree

[F468](../00468-recsa-rolling/README.md) can advance through a
changing tree using a few small CUDA graphs. Does it still save time
if we include position selection, new parents, the full vocabulary
and feeding back actual samples? Give dense attention the advantage
of [F458](../00458-recsa-latency/README.md)'s fixed positions and a
single graph dispatch per 64-token interval.

## What to time

Use F420's frozen readers, F464 compact KV for the tree and the
preceding BF16 dense cache for FlashAttention. Same RTX 3090,
one stream. Use the first F468 prompt at each of the first four
capacities, then 131,072 and 262,144. Always end at capacity after
256 steps. Each reader sees the same open prefix, first real ID and
Gumbel noise. After the first input it sees only its own samples.
Use the F468 seed of the first window at matching lengths, and
473001 and 473002 at the two new cutoffs. Keep temperature .85.

Tree uses F468's dynamic graph per carry depth including a launch
per position, without logging all logits. Use the original dense
incremental updates with a CUDA graph specialized to 64 successive
known positions, four separate captures to advance the 256 steps.
On both arms the current ID stays on device. Each scores and samples
the full 10,000 words. Draw the random arrays before timing to ensure
the identical noise used by the independent sampler. Report noise
preparation, cache allocation, prompt ingestion, graph preparation,
capture alone and first use, separately from steady decoding. Log
live KV bytes and the size of the shared noise. Do not extrapolate
one-time costs to any other machine. Gross wall preparation includes
warm steps in the setup implementation. The dense graphs are
specialized to the horizon. Include a separate direct measurement
of 2,048 rolling tree steps on F468's 262,144 window. Give no ratio
for that unmatched length.

## Protocol and decisions

Warm up twice. Then eight timed pairs at each length. Alternate arm
order by pair, sweep and length. Reverse length order on the second
sweep. Use synchronized wall time as primary, device events as a
check, and medians by sweep. Exclude rewinding and report validation.
The 1.10× steady throughput test must pass on both sweeps at the two
largest lengths. Negative if both sweeps miss either of those lengths,
otherwise inconclusive. Report the first sustained crossing at all
larger sizes. Give the timing of a single decode with setup as a
diagnostic only. Compare each reader's words and cache against its
own eager reference. The weights and histories differ after sampling.
Throughput is not a quality test.

## Integrity

Require F468 logs, archived early samples and cache fingerprints,
poisoned unused tails, agreement with independent eager generation
at both precisions used, changing a draw, graph count and storage
controls, and no other compute client before and after each series.
Stop on any discrepancy. Recompute fingerprints in a fresh process on
the 3090. Audit the raw schedule, costs, array shapes and decisions
on CPU. Keep closed text sealed. No weight changes.
