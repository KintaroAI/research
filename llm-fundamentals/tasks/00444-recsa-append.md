# F456 · Does the tree actually work one subword at a time?

[F429](../00429-recsa-scale/README.md) found an elapsed-time
crossover for prompt processing. Generation reuses past keys and
values. A dense decoder should not have to reread a complete prompt
from scratch and neither should a tree decoder.

## Question

Can the chronological tree store only closed summaries, update at
most one group per level when a new token arrives, and recover
the prefill predictions? No auxiliary retrieval or extra training.
Use F420's Dense and Learned models, F423's layout and F257 report
text. Evaluate the usual residuals and projections on GPU 0. Keep
BF16 linear operations and FP32 normalization. Store rotated dense
keys and values in BF16 as in F258. The recursive cache keeps
unrotated normalized keys in FP32 and values in BF16 as in F423.
Report this asymmetric storage cost. The walks assign positions by
local rank, while dense positions are absolute.

## Streaming algorithm

Reserve a fixed upper bound for a run. Place chronological leaves
in order, followed by ranges for successive groups of eight.
Never publish an unfinished node. A cache initialized by batch
prefill may retain only completed groups and valid leaves. The
frontier itself is mandatory in each descent and contributes no
parent readout. At each append store one new leaf. When the count
becomes divisible by eight, pool exactly the last eight completed
records once. Carry the new parent upward under the same rule.
A walk must use the same rank, deterministic ties, softmax and
branch count as F423. No past-token hidden states may be recomputed.
Update work amortizes to constant for fixed width, worst case
logarithmic. Tree reads score at most 64 slots per level. Storage
is linear in the reserved capacity. No rebalance or eviction.

## Qualification and decision

On synthetic fixed QKV first check every carry through 4,096,
all prior completed cells stable, roots, chronological leaves and
the number of summaries written. Compare direct prefill against
streaming on identical QKV and on the same initialized cache with
different finite future contents. Include ties and depth changes.
Require BF16 output within .01 maximum absolute error and identical
parent sets on equal keys. Verify the first append after prefill
for the two real readers and that hidden suffix corruption leaves
earlier outputs unchanged. Require dense and tree causality. Check
reference F431 scores on the 1,024-position subset.

## Real readers

Use the first eight disjoint 65,537-token windows in the open report
stream. For each of the four lengths 1,024, 4,096, 16,384 and 65,536
take the matching prefix. Evaluate the final 256 predictions per
window, feeding actual words in both cases. Compare one full forward
pass with a batch prefill stopping 256 tokens earlier and 256 streaming
updates. Preallocate to the tested length. Check that every closed
prefix and pointer remains unchanged and record all true-target losses,
top-one IDs and full-distribution divergence for each position.
Report memory bytes actually reserved for K and V, valid tree levels,
appended cells and full coverage. Keep batch size one. Include every
target, even across story separators.

Use mean KL from full to incremental forecasts, top-one agreement,
change in bits per actual subword and 99th percentile absolute
target loss change. Also show the largest error and inspect the
tail for qualitatively changed predictions. Require at every length
mean KL at most .01 bits, top-one agreement at least 97%, absolute
mean loss change at most .01 bits and at most .5 bit at the 99th
percentile. A missed point gate falsifies fidelity. Exact arithmetic
equality for full readers is not expected because projections use
different batch shapes. Test Dense separately as an implementation
control. A failure in either reader blocks speed claims for that
implementation. No parameter changes, no cross-architecture quality
claim and no latency claim here.

Save all curves and diagnostic worst examples. Require a fresh
replay and independent CPU check of target alignment, summary counts,
storage, tail metrics and all thresholds. Stop for a failed setup,
nonfinite values, failed replay or timeout.
