# F174 · Can bounded search find the keys a trained head actually used?

**29 December 2026** · [Catalog](../../LONG_CONTEXT.md) · [F157](../00157-story-normalized-long/README.md) · [F161](../00161-tree-long/README.md) · [F164](../00164-sparse-layers/README.md)

## Decision

Before changing the Transformer, determine how much of the original
attention to distant text a query can recover. F161 gained on loss
without needing much older information. F164 could copy under a mask
yet lost ordinary quality. Keep these two questions separate.
This diagnostic uses the original full-attention history in every
layer, including the original queries. No claim about deployed loss
or speed follows. No updates or closed exam.

## Design

Freeze both final F157 Dense checkpoints with F151 normalized Q and K.
Use the first 32 nonoverlapping 8,192-byte rows of F146 validation.
Score positions 4,111 to 8,175 inclusive in steps of 32 (128 per row),
all four heads and four layers. Use FP32 on GPU with TF32 off.
For each position keep the causal part of its 128-byte block and
the previous block exact. Earlier material is remote.
Each search can open four remote 32-byte leaves per head per query.

Build a binary tree by merging adjacent means. Expand the selected
nodes into two children. Add the newly complete left sibling when
the remote boundary splits a parent. No incomplete summary may
influence a choice. Rank at most nine children, retain four per
depth, and record every rejected child once. Prefer lower indices
on ties. Compare these choices on identical inputs.

* First and Recent choose earliest or latest leaf blocks.
* Rotated uses a cyclic shift of 17 coordinates on the query for
  ranking alone. Mean scores a node by Q dot mean(K).
* Bound sums the coordinate-wise best products over the node's
  key extrema, a loose upper bound inspired by Quest.
* Flat ranks all leaf means. Mass ranks all leaves by the sum of
  exact attention probabilities. Both require a scan. Mass gives
  the best possible coverage at this leaf budget.

Measure remote probability captured by exact leaves divided by
all remote probability, per query. Also measure the absolute
mass of the remote region, coverage of its highest-mass leaf and
the relative RMS attention-output error over all sampled queries
and coordinates. For Mean, measure both dropping rejected nodes and
retaining one summary per rejected node with its log count added
to the logit. Keep the local and exact leaves once each.
Compute error relative to the original full value output.
Break down by head and layer. Save per-row totals.

## Checks and interpretation

Verify F157 identities and corpus, plus agreement of the full reference
with the actual dense head within 0.0001. On a constructed memory
covering all 128 possible remote leaves with distinct cues, require
both Mean and Bound to retrieve every requested leaf. Values must
depend on the retrieved key. Require a deliberately permuted query
to miss at least 90%. Check disjoint complete coverage, finite values,
causal suffix invariance and agreement with independent scalar descent
including unequal prefixes. Requalify after any input, model, search
or scoring change. Stop before the full comparison on failed setup.

Primary comparison is Mean against the strongest of First, Recent and
Rotated in average remote coverage. Require a gain of at least 0.10
on each start and positive paired 95% bootstrap lower bounds against
all three (10,000 draws over rows, seed 174). Use F162's ten-point
practical margin for a large retrieval effect. A bounded search
must also capture at least half the Mass ceiling on both starts
to justify testing it as a replacement on ordinary text. A failed
threshold is negative. Split starts are inconclusive. Bound, Flat
and the effect of retaining summaries are explanatory. If Mean
fails, use the gap to the flat and full controls to identify the
next change. Stop on any invalid measurement or after 20 minutes
of compute. Keep these open diagnostics separate from later report text.

### Setup correction before scoring

Changing just the high bit of the constructed query left the original
in four finalists on 64/128 queries. Both searches found all 128 clean
locations and the dense check passed. Preserve that near-miss result.
Use the full seven-bit complement as the damaged control to test the
original 90% threshold, then repeat all setup checks. The Rotated
natural-text comparator and all decision rules remain unchanged.
