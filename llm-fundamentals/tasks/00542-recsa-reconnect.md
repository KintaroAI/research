# F554 · Reread a neighborhood with the same weights

[F543](../00543-recsa-continuous/README.md) scored continuous story
endings. Its protected tree helped after interruption but recovered
only 3.5% of the drop from intact predictions. How much of the
remaining loss comes from keeping distractors in hidden states?
Hold the locator and model weights fixed. Recompute a short prompt
from original text instead of temporarily changing eight keys.
Separate the effect of local context length from memory.

## Predictions

Reuse all 2,048 reporting triplets and all 128 targets from F543.
Keep the 128 pilot stories separate. Use only F435 DenseLong terminal
weights, also used by F543. Break the end into four nonoverlapping
blocks of 32 subwords. Each forecast sees the actual preceding
subwords. At each block boundary use just the existing F543 Tree
choice for the first question. Never use the next 31 addresses to
select a passage. Read the 128 contiguous subwords centered on the
selected group of eight, clipping the start to the interval that
keeps the whole read in the 15,744-ID archive. Keep the exact text,
discard the stored activations, and perform ordinary dense causal
attention on the stitched prompt. No training.

Local comparisons use only the last 32, 96 and 512 subwords of
the stream before each block. Evaluate three additional prompts
using the same 32 visible subwords as the locator.

* **Tree** prepends the selected 128-ID neighborhood.
* **Far** shifts the centered window start by half of the legal
  range modulo the number of starts, inside the same story's
  archive. It measures the value of a distant, usually unrelated
  context of the same length.
* **Adjacent** prepends the contiguous preceding 128 IDs.
  This is ordinary local attention with an initial length of 160.

In Interrupted only, a diagnostic prepends the final 128 IDs up to
the true end of the older prefix. This uses a supplied address.
The read can include earlier filler. This is a diagnostic of
room for better selection. Its placement can skip already visible
words preceding the last 32 and cannot be interpreted as an upper
bound. Use F543 Age4 and Protected Tree as archived references.
They use different contextual computation and search schedules.

## Can a fallback protect intact text?

Use Local512 as the fixed baseline. Mix its next-subword forecast
with Tree, starting with equal weight at the beginning of the
128-position evaluation. At every subsequent position use Bayes'
rule with the previous observed outcome. Carry the weight across
block boundaries even as both contexts refresh. This protects
the total sequence cost relative to either expert to within
one bit on 128 subwords. It offers no such per-word protection.
Score identical rules with Far and Adjacent replacing Tree.
Also measure the alternative of restarting the mixture each
32-ID block. A one-bit bound then holds separately per block.

Primary is the carried Tree mixture. Require at least .020 bits
per ID saved versus Local512 on Interrupted, positive with 95%
lower bound, and at least .010 versus each matched mixture,
also with positive lower bounds. Require at least .010 difference
between Interrupted and Removed savings versus Local512 with
positive lower bound. Both Intact and Removed mean cost above
Local512 must stay at most .005 including their 95% upper limits.
Record a second decision on whether the system also beats F543
Protected Tree by .020 bits on Interrupted and loses at most .005
in Intact and Removed with the same bound rules. Test comparator
and reference outcomes separately. A point miss is negative and
a bounds-only miss inconclusive. Use 5,000 paired bootstrap draws
of complete story triplets, seed 5541.

Before admission bind all inputs and placements. Recheck the
reader with dense logits against the equivalent manually built
causal path and changing unseen IDs. Require the supplied prefix
to beat its displaced control on the reserved pilot by .015 bits
on average. Check exact placement and availability, normalization,
Bayesian updates and statistical verdicts. Verify every forecast
in a fresh process, independently check prompt construction,
costs from saved correct logits and log normalizers, posterior
updates, paired comparisons and ceilings on CPU. Report input
positions, vocabulary projections, comparisons and the one-bit
ceiling. This test assumes a block clock. No story boundary or
support label can adjust the policy. The 128-ID evaluation
boundary and minimum suffix length can favor short contexts.
No speed claim, training or closed exam.
