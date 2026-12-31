# F464 · Are full precision keys necessary to keep the same routing behavior?

[F456](../00456-recsa-append/README.md) and
[F458](../00458-recsa-latency/README.md) kept FP32 tree keys.
The extra summaries alone add about 14% at large lengths.
Including the wider keys brings this to 71%. Can a tree cache
get close to dense memory by storing keys in BF16 as well?
Check changes in the actual paths even if most words agree.

## One storage change

Start from F456's exact tokenizer, reader, pool and prefill.
On writing the cache round **all keys** to BF16. New carries
read stored children, convert them back to FP32 and apply the
same learned pool, then round once to store the parent. All
values stay BF16. The bulk prefill still forms complete summaries
from full precision activations before storing them. Avoid
allocating any FP32 mirror. Read using the original Triton walk
and the same FP32 arithmetic on queries. Compare to unmodified
FP32-key streaming from the identical prompt. Log the size of
all live K and V buffers separately from temporary scratch.

Replay all eight disjoint F456 open report windows at 1,024,
4,096, 16,384 and 65,536 positions. Append the last 256 true
subwords one at a time. Do not change any earlier cached
vectors. Check F456's original streaming outputs against the
archive at each length. Capture selected groups at every level
for both versions. Treat a difference in any selected parent as
a routing change. Report how often any of the 16 layer/head
paths differs, per-depth changes, differences in next-word
guesses and divergence conditional on a path change. This can
reveal associations. It cannot attribute each loss causally.

## Criteria

Use F456 fidelity limits with FP32-key streaming as reference.
At every length require mean KL below or equal to .01 bits,
top ID agreement at least 97%, absolute change of average target
loss at most .01 bits and p99 absolute change at most .5 bit.
In addition require no more than 1.15 times F456 dense KV bytes.
For a separate routing claim require every path unchanged on
at least 90% of queries at every length. These are descriptive
thresholds on the stream, with no interval claim. Report maximum
loss error, worst KL, and counts of changes exceeding one bit.
Score large shifts even when the top ID agrees.

## Checks

Require F456 verification, unmodified forward outputs on short
prefixes, trace on/off equality, tie controls and future
isolation. Check exact recursive BF16 storage against a separate
carry reference, including a block containing both prefetched and
appended children. Stop for a failed comparison, nonfinite
values or timeout. Require fresh evaluation of every array
and an independent CPU audit of alignments, sizes, path changes,
summary metrics and verdicts. No model updates and no timing claim.
