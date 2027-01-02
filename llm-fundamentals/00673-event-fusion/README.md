# F673 · Fuse two readers and keep the event together

**In progress** · [Plan](../tasks/00661-event-fusion.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can balanced evidence from two frozen pointers repair role direction without promoting background words?

Use the F672 TinyStories and E5 contextual pointers unchanged. Recompute each score from the same features. Verify the cached feature hashes and reproduce the original F672 ID and strength bytes. No additional training. Use the original study and new-name panels. Keep the confirmation pairs separate.

## Design

Divide each reader’s three logits by the respective median margin of the true token over the strongest other token in the F668 eight-piece training clauses. This uses training answers only. Average the two sources equally per token. Require positive calibration margins.

Compare three combinations. Free selects independent winners of these scores exactly as in F672. Bound chooses one entire clause by the sum of the three winning calibrated scores and sends its winners together. Locate uses the E5 scores alone to choose a clause and both readers within the clause. No wording, answer or placement controls the switch. Pass three ID and FP16 score pairs. Locate needs a separate FP32 clause priority for its parent decision, so charge 16 bytes there. Bound recomputes the priority from stored FP16 strengths. Use leftmost ties. Reproduce the individual native outputs as controls. Compare with a flat implementation and require agreement after reloading all bytes.

Use the [frozen gates](../../EVENT_SUMMARIES.md). Require a candidate to beat both F672 readers on total 64-piece exact transfers. Count complete groups, wrong clause, new actors and role similarity separately. Prefer the smaller message, then the highest minimum held 64 group score, then earlier listed arm. This is one event type and two feature sources. Record failures before trying an alternative. Cap this study at 45 minutes.
