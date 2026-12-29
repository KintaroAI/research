# F186 · Can a sparse reader still use two distant facts?

**29 December 2026** · [F180](../00180-search-tiled/README.md) · [F185](../00185-search-shift/README.md)

## Intervention

Use the qualified F185 one-byte readers, frozen, in FP32 on the
4090. Evaluate both the original and additional synthetic probes
from F185. Each contains 96 matched groups with both label swaps
and both questions. Keep prefix computation identical across final
read interventions. No fit, pass through training examples, or
closed exam. Disclose which modes still have dense work.

* Full uses the native reader at all positions.
* Shared uses F180 Time32 at every position. The 32-byte tile's
  first query selects for the whole tile, before the question is
  present. Keep the previous block and causal current block exact.
  In the last tile 56 remote leaves compete for four exact slots.
  Each rejected node contributes eight counted means.
* For every other arm keep that same sparse prefix in all four
  layers. Change only the very last row of each layer. Fresh uses
  the final query to select four remote leaves. Recent selects
  the four newest. Marked prioritizes leaves containing the two
  literal @ characters in remote text, then uses recency. It does
  not know which key or digit is correct. These three use the same
  hierarchy, local mask and summary budget.
* AllFinal reads every position on the last row in every layer.
  If it fails too, earlier compression has changed the useful states.
  If Marked passes where Fresh fails, suspect the coarse ranker.

For each arm measure whole groups, individual hits per band, decoys,
sensitivity to questions and swaps and per-head requested and decoy
leaf hits at the last position. The two records fit within the
budget. Their unconditional recovery alone cannot show query-specific
routing. Report question-driven address changes as a separate measure.

## Checks and decision

Require checkpoint and F185 input identities, native predictions
and control competency on both probes. Validate the final-row
implementation with a separately computed F180 tile, FP64 NumPy
Fresh and Recent comparisons, coverage, causal edits inside the
final tile and known marked and recent leaf addresses. A suffix
edit must leave all earlier predictions unaffected. Stop on failed
admission, nonfinite reads or 15 minutes compute.

Keep the F184 gate of 116/128 per band and 72/96 complete groups on
each probe. Adopt Fresh only when it qualifies and beats Recent
by at least ten complete groups and is no worse than Shared on each
probe. A split by start is inconclusive. Even if negative, measure
the gap to Marked and AllFinal before deciding what to change.
