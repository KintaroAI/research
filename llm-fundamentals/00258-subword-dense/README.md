# F258 · Can the subword reference read the earlier name?

**Planned** · [Protocol](../tasks/00246-subword-dense.md)

Train the tied 14,098-row table on the ordinary text range only.
Qualify whole names and ordinary costs before testing compression.

## Measurement repair

The first run finished training but failed its independent passage
cost check. The 3D FP32 reduction disagreed by 0.0002689473 bits at
one token. The predictions agreed. A row-wise FP64 check obtained
0.05915941 bits against 0.05889033 previously. Hold out the entire
attempt. The amended plan adds a known passage-reduction control.
