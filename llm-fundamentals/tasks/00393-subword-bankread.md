# F405 · Finding an exact quote across 8,192 stories

[F398](../00398-subword-twinroots/README.md) finds 98.46% of the
requested passages **inside a supplied story**. Can the same keys
find the story too? The shuffled control picked the correct half
91.19% of the time despite shuffled local labels. Global in-batch
training still identified the story.

## Wider bank

Freeze F398 Hybrid, F398 Shuffled and [F381](../00381-subword-traverse/README.md)
Three. Use their existing report inputs, first 128 subword IDs
per story and all eight aligned eight-ID quotes per record. Keep
the archived order. Partition 8,192 records into consecutive
blocks of 1, 8, 64, 512 and 8,192 records. Each block contains
two closed 64-ID candidates per record. Hybrid and Shuffled
generate a single key from each independent 96-byte packet.
Three generates two keys from one 192-byte packet. At each
width search all candidates in the block using only the exact
quote. The full bank contains 16,384 candidate halves.

Use the original first-decision vectors produced in FP32.
Rank by exhaustive dot product accumulated in FP64. The
temperature is common to all candidates so omit it. Earliest
address wins exact ties. Check that this reproduces the original
local top choices on the pilot. Report recall at 1, 16 and 128,
capped at bank size, for each learned key. The shortlist is a
diagnostic of whether the true half remains available. It gives
no answer by itself. All scans are exhaustive. Account separately
for payloads, a potential cache of full keys and checkpoint sizes.

## Read after selection

At the widest setting actually open the winning half for both
Hybrid and Three, follow their two lower choices and decode the
selected passage's second eight-ID leaf. Repeat for a supplied
correct half and for a damaged index that advances every key's
address by 8,192 halves modulo 16,384. Measure the address, exact
answer, joint return and individual answer IDs. Count top ranks
with the same damaged permutation. Shuffled is a diagnostic of
the top decision only. Compare to the true address upper bound
for each unchanged writer. Check all chosen answers against the
archived full expansion at the selected address.

Include the same-price F381 six-ID literal and an exact eight-ID
lookup, with earliest occurrence winning and no index cost
included. Count duplicate cues across the entire report panel,
break out unique eight-ID quotes and measure the fraction where
the selected location contains the same quote. Original source
location and answer together remain the primary joint metric.
Ordered blocks are an offline lookup test with access to all
records, including later records. No causal prediction claim.

## Gates

The primary reader is Hybrid in the full bank. Require at least
25% of target halves in its top 16, at least 10% of the writer's
true-address exact answers returned jointly from one chosen path,
and positive lower paired 95% margins over the damaged index
for both top-16 recall and joint returns. Resample 8,192 whole
query stories with replacement 5,000 times using seed 4051.
Keep the bank fixed. Treat all comparisons with Three and the
shuffled key as diagnostics. One start on a repeatedly used
open panel. No new training. Keep the closed exam sealed.

Before scoring, authenticate F398 and its inputs and replay all
4,096 pilot choices from each top scorer. For Three and Hybrid,
the one-story winner must reproduce every pilot passage choice
and its answer from the full read. Verify the literal wire, exact
duplicate handling and earliest ties. In the 1,024-half pilot
bank require at least five points of top-16 lift over the damaged
permutation for Hybrid. Stop on failure or nonfinite scores.
Limit each GPU pass to 1,200 seconds. Reproduce from the original
checkpoints and wires, then independently recompute all ranks,
paths, answer metrics and gates on CPU.
