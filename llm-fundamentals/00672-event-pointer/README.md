# F672 · Separate role selection from copying identities

**In progress** · [Plan](../tasks/00660-event-pointer.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can three learned attention queries assign the right roles to actual words across constructions, including unfamiliar names?

Use each F671 frozen word or contextual feature source. Score every word separately for giver, item and recipient using a shared linear map of normalized token states. Supply no candidate masks, sentence labels, query names or event locations. Each role passes only its winning token ID and score up the tree. This is a supervised extractive control with a fixed max merge.

## Design and limits

Reuse the verified F668 split, seed 672 and random length batches of 128. Fit three queries per source for 2,000 AdamW updates at 0.003. Use the summed negative log probability of the three identity labels over the entire passage, including any repeated mention. The fit sees no gold location. Include 500-update readings. Do not fit the merge. At inference round scores to FP16 before comparison, use exact uint16 word IDs, keep the left occurrence on ties. Three ID and score pairs cost 12 bytes at every node. Decode the three IDs directly. A fixed map from raw IDs to words is permitted. No article, grammar rules or decoder at inference.

Require the same [event thresholds](../../EVENT_SUMMARIES.md) on learned transfers, with explicit qualification as an extractive design. Count all three winners inside the correct clause separately to expose accidental filler matches. Check exact identity, identical score ties, shuffled and reversed roles, stored-wire fidelity and a second flat argmax scorer. Require selection to respond to name reversals, with an independent value-only swap at fixed scores. A lexical score alone cannot consistently change its ranking when only name order changes. Compare local match using role-by-role identity agreement independently.

As a separate check with no training, use 12 additional names at eight pieces from F271, replacing Nemo by Andy because E5 splits Nemo. Use Tommy, Benny, Teddy, Sammy, Fred, Andy, Freddy, Remy, Peter, Jerry, Mimi and Lisa. Require one-to-one tokenization and test all 66 pairs, eight objects, four families and four variations per family. Keep the 80 reserved pairs sealed. No general claims about solving multi-event inputs or arbitrary text. Cap at 45 minutes.
