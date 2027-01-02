# F668 · Who gave what to whom in a stored passage?

**In progress** · [Plan](../tasks/00656-event-roles.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can one supervised readout recover the whole transfer from the supplied frozen root across wording, people and placement?

Use the F257 subword vocabulary and F263 Mean (SHA-256 c8920645e429ab80c90d7e203ab6d5ee639a25b2400b9d371161d3a461f40c52) on an RTX 3090. Serialize two FP16 vectors of width 256 per node. The direct readout receives only the root, without depth, text, child, cast or position. The frozen decoder with depth is a separate diagnostic.

## Panel and decision

Use 32 names, eight objects and F271’s eight templates. Order unordered pairs by cyclic distance within the name list. Train on distances 1–10, evaluate 11–13 and reserve 14–16 for confirmation. Split before rendering. For each pair, object and family cross the two directions with both mention orders. Keep filler identical across all four, include distracting names and objects and allow only one transfer. Train on the first two families. Reserve sent/took and double-object/passive. Use one eight-piece clause at every depth. Train on all aligned positions except index 1 at 32 and indices 2 and 5 at 64, zero-based. Evaluate all 15 positions across 8, 16, 32 and 64. Reserve within-leaf offsets and multiple transfers for later.

Preflight the vocabulary, strict text parser and splits. Exercise the exact scorer with lossless role vectors and permuted messages, and with first-name guesses. Test the actual writer path at each depth, including new positions. Stop for broken transmission, missing groups or label errors. Imperfect decoded text is a result.

Cache roots once. Fit a shared two-hidden-layer MLP with three categorical outputs by summed cross entropy. Use seed 668, batch 256, AdamW at 0.001, 8,000 updates with 500 and 2,000 inspections. No checkpoint selection. First check the same fit can recover at least 99% from known role vectors in 500 steps. Report shuffled root and reversed controls, answer identity and errors by field, whole triples, four-row joint recovery and a pair bootstrap. Separately decode the saved root with the supplied depth and apply a stipulated grammar rule. Check token recovery and input integrity independently. This test does not measure routing, spontaneous meaning or open vocabulary.

Use the [campaign criteria](../../EVENT_SUMMARIES.md). If the direct reader fails but the grammar control succeeds, test a different access path. Never treat a reader failure alone as erasure. Cap this study at 65 minutes including setup.
