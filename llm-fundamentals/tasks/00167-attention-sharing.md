# F179 · Can neighboring queries share a search, then vote separately?

**29 December 2026** · [F178](../00178-attention-replay/README.md) · [F177](../00177-search-groups/README.md)

## Hypothesis

Lag roughly preserved peak hits but more than doubled output error.
Maybe the selected passages stay useful while the weights must change
every byte. Replay only recorded states. No model, training or GPU
needed for this test. The closed exam stays sealed.

## Methods

Use F178's four archived cases, all 16 heads, four 128-byte spans
starting at positions 4096, 5376, 6656 and 8064. These are block
boundaries. Each span has an identical remote prefix for all its
queries. Evaluate the 512 queries per head in order. Use the same
local and remote budgets as F178 and its independent reference.

* Compare Tree, Recent and Lag as before. PrevRoute uses the previous
  recorded query only to select the route against today's completed
  prefix. Weight the chosen entries with the current query.
* Share8, Share32 and Share128 search with the first query in each
  aligned tile once. Retain just the addresses of selected leaves
  and rejected siblings. Recompute all weights from the true current
  query. Local reads include only the available part of this block.
* Repeat Tree, Recent and the three sharing intervals with F178's
  Time8 summaries. This is a separate read budget. Each selected
  exact block is unchanged by this subdivision.

Compare combined relative RMS of the output, total variation of the
attention distribution, remote exact probability, strongest-block
hits and counted index probes. Check each layer. Use report row 32
on both starts for the decision and validation row zero as a second
descriptive passage. These inputs are open and already inspected.
Counts are distinct from timings and do not imply a GPU speedup.

## Qualification and decision

Bind to the F178 source and capture. Verify native FP64 outputs
against saved answers to 0.0001 at all sampled positions. Check
an unchanged prefix against future edits, equality at each tile
start, equal leaf budgets, refresh counts, no shared weights, and
the ability to detect using the wrong query. Require exact agreement
of the retained addresses with an independent direct descent on
sampled tile anchors. Stop for a failed check, an unavailable group
or after 20 minutes of compute. Recheck any changes to record layout,
policies or scoring.

On each report start require sharing to cost at most 0.01 in relative
RMS and 0.01 total variation above its unshared search. This is below
half the observed Tree advantage of about 0.027 relative RMS over
Recent. Require at least half of that policy's actual RMS advantage
over the matching Recent control to remain and at least a factor
of eight fewer index probes. Pick the largest common passing tile
per budget. If the starts disagree on whether any tile passes, call
the outcome inconclusive. Keep layer and peak-hit failures visible.
Only advance to batched causal attention if at least one tile passes.
Compare full-reader loss and speed before recommending any change.
