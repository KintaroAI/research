# F246 · How much coarser can the initial four-path read be?

[F242](../00242-path-transfer/README.md) recovered hidden
spellings on 203 and 199 of 256 paired stories. Most first
letters lay in two-key summaries. Increase initial group widths
without changing the prompts and test whether a short search
still finds the original keys. Larger averages could weaken
the signal needed to start down the right path.

## Matched readers

Use both frozen F157 Dense checkpoints, F242's exact 256
stories and eight pilots, the same 8,192-byte prompts, FP32
on one RTX 4090. Keep Recent unchanged in layers one to three.
In layer four keep the current causal 128-byte block and four
preceding blocks exact. For the older region preserve each
node's position and span. Initially combine adjacent groups
within each node at factors 1, 2, 4, 8 and 16, including older
nodes that held individual keys. Each node goes from 128 to
128 divided by the factor possible starts. Use exact group
multiplicities in the attention bias. Never merge across nodes
or keep duplicates. All original subnodes stay available.
Only the scored fourth-layer queries are evaluated.

* Base stops at this new initial cover.
* Key4 starts at the four highest unweighted query dot mean
  key scores among pooled entries in each head. Follow the
  better-scoring child, keeping its sibling, until reaching an
  individual key. Use a single count-weighted softmax over
  the resulting disjoint partition.
* Shift4 moves each starting choice by half a node at the
  new resolution before following the same descent. Compare
  active and padded costs, checking equal work per head.
* Key32 and Shift32 apply those rules at 32 starts as a wider
  read diagnostic. At coarse resolutions many of the original
  and displaced starts can overlap. Report that overlap.

## Primary decision

**Can four paths tolerate two additional levels?** A factor
of four gives at least eight original keys behind each first
letter in these stories. Require the following for Key4 on
both starts at factors 2 and 4.

1. Win at least 80% as many paired cases as **each** of F242
   Dense and F242 Key4. Require positive median spelling
   influence. Equal stories do not guarantee equal wins.
2. Beat Base and Shift4 at the same resolution by at least
   five percentage points each in paired wins, with a strictly
   positive lower 95% paired bound in both comparisons.

Report the deepest consecutive factor clearing these criteria
and both larger factors separately. On failed factors call a
wider read a rescue only if Key32 meets both count floors with
positive median influence and gains five percentage points
or more over both Key4 and Shift32 with positive paired lower
bounds on both starts. This diagnostic cannot change the primary
decision. Use 5,000 paired whole-story bootstrap draws shared
across factors and starts with NumPy seed 246.

## Readout and checks

Score log probabilities of both complete candidate spellings
under both versions of the earlier name. Each byte uses the
preceding logits. Require both strict matching preferences
for a paired win. Report gains, losses, correct spelling cost
and median half change in log odds. At each factor count active
and padded key comparisons, splits and individual coverage.
Measure how often any starting group overlaps the name at the
first answer query, how many selected groups miss it, and how
often a whole earlier name reappears as individual keys. Outside
groups need not be irrelevant. The known name locations enter
the audit only. No training, privileged selection or closed exam.

Verify F242's archived prompts, weights and code. Reproduce all
original Base, Key4, Shift4 and Key32 scores and paired choices
at 1×. Check all partitions and original-key access, matched
dot counts, future edits and visible changes. Compare all pilot
policies to direct FP64 interval attention. Recalculate results
from freshly loaded weights with alternate FP64 spelling reductions
within 0.000001, then independently audit decisions, costs and
intervals. Stop on a [failed prerequisite](00234-path-coarse.json),
nonfinite scores, verification failure or ten-minute total GPU
timeout. Such a stop is inconclusive. A qualified miss is negative.
No selection of widths or thresholds after seeing results.
