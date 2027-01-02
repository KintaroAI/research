# F671 · Do pretrained word features transfer the roles?

**In progress** · [Plan](../tasks/00659-event-features.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can prior language features rescue shifted phrasing without any supervised examples of that construction?

Reuse the F670 writer, real F668 panel, seed, schedule, two FP16 slots and score gates. Replace the embedding table by a trained linear projection of frozen language states with per-token layer normalization. Run a lexical lookup and a contextual version of each source. The F258 reader is local and causal, the F612 E5-base-v2 encoder is bidirectional. Interpret comparisons within a source. The larger model has different data, size, vocabulary and layer depth.

## Test

For F258 use terminal.pt with digest 9b493b9a5d4ff9907e4a6a0fc0be1887efe522e7ca8baf46b92fce653b384b9b. For E5 use the six pinned F612 files at revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd. Use each word table or final hidden states in that model’s usual passage format. Use only the states at the eight original pieces, before pooling. Require distinct WordPiece identities and verify exact tokenization. Cache repeated 8-piece leaves by literal input, never by answer, split label or location. Frozen features are computed per clause only. The writer only sees the projected vectors. Check a fresh encoding against cached rows and confirm gradients and stored answers at every depth. Normalize each token independently. No statistics from other examples.

Run all four fits with the F670 schedule of 8,000 updates, including the 500 and 2,000 readings. Use the same sampled IDs and initialize the shared writer identically. Score exact triples, four-row groups, reversal and permutation controls, raw similarity and per-template behavior. Report gains and losses on the same identities between word and contextual versions at 64, with a paired interval by unordered actors. Require all [event gates](../../EVENT_SUMMARIES.md) before claiming success. If several pass, rank by the lowest held-position group score at 64, then smaller frozen model. Keep confirmation actors sealed. If only shifted syntax fails again, test a reader that copies token identity separately from assigning roles. Cap this study at 70 minutes.
