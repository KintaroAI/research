# F230 · Can fixed nodes replace moving bands?

**29 December 2026** · [Proposal](../../LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
· [Fold](../00223-fold-front/README.md) · [Placements](../00217-prompt-shift/README.md)

## Decision

Can we keep a permanent set of interval boundaries and the useful
part of Fold128's quality at equal attention slots? A naive binary
forest collapses to one root at powers of two. Split some roots at
read time to protect recent detail. A matched policy preferring old
blocks tests whether placement matters.

Use the two frozen F157 Dense readers, FP32, 4090, 8,192 bytes.
Protect the current causal 128-byte block and the previous 1, 1,
1 and 4 blocks by layer. Partition all older complete blocks into
aligned binary ranges by carrying whenever the newest two roots
have equal sizes. A leaf stores 128 entries and an internal node
stores 128 consecutive pair means over its two children. Each
vector votes in proportion to its count. Construct the tree once
per prompt per layer. Completed nodes never change within a prompt.
No training, cross-prompt reuse, time cues or exam data.

* Dense and Fold128 use F223. Recheck Dense on F217's 256 late
  pairs, both starts. Use F223's 32 ordinary report passages.
* Roots reads exactly the binary roots.
* Recent repeatedly replaces the newest splittable range by its
  children until it has as many ranges as Fold128 age bands.
* Old uses the oldest splittable range. All splits operate on
  immutable children, independently of tokens, heads and queries.
  Charge padding, time and peak memory. Root counts vary. Use the
  same padded width for all three tree methods.

## Gates and outcomes

Test every partition up to 62 old blocks for exact coverage,
alignment, count weights and the slot match. Test node immutability
by extending prefixes. Compare the implemented kernel to a direct
FP64 calculation on both exact windows, including a long merge.
Change the future on native 8K inputs and check earlier logits,
later sensitivity and the common Dense prefix. Reproduce F223's
ordinary loss and F217's Dense preferences and log probabilities.
Require 80 Dense pairs in every gap and seed. Verify at least two
pilot stories for every tree alternative with independent scoring.
Use the [numerical gates](00218-forest-frontier.json) and stop
before comparison on a failed gate.

Primary success requires Recent within 0.005 bits/byte of Fold128
on each start and at least 80% of the matched Dense count on
each gap and start. These use the F223 placement margin and F227
paired target. Separately test whether Recent beats Old by 0.005
bits/byte and with a positive lower 95% bound on both starts.
Report the 1.25× Dense throughput check separately. Count correct
changes under both earlier spellings, wins gained and lost, cost
of the matching candidate and first-mention coverage. Give 5,000
whole-passage or whole-story paired bootstrap intervals with NumPy
seed 230. The two gaps are 256–511 and 640+ intervening bytes with
128 cases each, shifted by 6,144 bytes. These are reused open tests.

Time four warm orders, forward only with resident inputs and
weights, 16 two-row batches, synchronized including packing and
logits. Compare like orders on one otherwise idle GPU. Exclude
compilation, input transfer and scoring. This is a parallel prompt
implementation. No incremental decoding speed claim. Check all
reported likelihoods by reloading the weights for independent FP64
reductions. Stop as inconclusive on nonfinite results, validation
disagreement or over 10 minutes per command.
