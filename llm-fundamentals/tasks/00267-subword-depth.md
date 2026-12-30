# F279 · How much text survives five successive merges?

[F263](../00263-subword-recursion/README.md) Mean recovered 98.28%
of IDs and 49.95% of full 64-ID blocks. Continue its checkpoint to
128 and 256 IDs. Test the detail left in one root when children and
original text are unavailable. This concerns retention. Two 256-wide
FP16 vectors cost 1,024 bytes, twice the 512 bytes of 256 uint16 IDs.

## Extension and controls

Use the same four-layer Transformer, Mean writer, four child queries,
decoder and FP16 channel at every edge. Copy all trained weights.
Append two independently trainable rows to the level embedding, both
initialized to the original third row. No new Transformer blocks.
Compare **Copied** before training and **Trained** after continuing
all weights. At each stage, write a contiguous 256-ID block once.
Test decoding from each of the following saved levels independently.

| Span per packet | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Packets for the same 256 IDs | 32 | 16 | 8 | 4 | 2 | 1 |

The four original 64-ID packets from Copied are the F263 detail
reference. All rows cover exactly the same source tokens. Also
spend just one packet by keeping one genuine 64- or 128-ID subtree
and guessing the most frequent training ID elsewhere, or repeating
that decoded subtree. Average across all choices of the retained
position. These controls expose a model that keeps only a fraction
of the text.

Use F257's open training, validation and report splits. The F146
source excluded canonical document duplicates across splits. Use
64 validation starts at multiples of 1,536 and 512 report starts
at multiples of 3,072. Within each panel the 256-ID spans do not
overlap. This keeps F263's total evaluation token counts and allows
the first 64 IDs to be cross-checked against every fourth original
report row. Passages can cross story boundaries. Familiar words,
shorter fragments and previously evaluated open data remain.
The closed exam stays sealed.

## Training

Use a fresh F263 AdamW optimizer, BF16 Flash attention and captured
updates on the RTX 3090. Sample eight independent 256-ID starts
with replacement per update, seed 2791. Train up to 60,000 updates,
1,000 linear warmup, peak 0.00015 as in
[F270](../00270-subword-binary/README.md), cosine decay to one
tenth, global norm clip one. Keep the F263 objective extended to
six equally weighted text cross-entropies and half the mean of five
one-step child cosine distances to detached targets.

To fit the budget, sample the shorter losses. All eight rows descend
freely from 256 and 128. Rows 1–2 also descend from 8, rows 3–4 from
16, rows 5–6 from 32 and rows 7–8 from 64. Use all subtrees of each
assigned row. Use the same rows for each parent's one-step loss.
Each sampled term is an unbiased estimate over independent starts.
This halves the number of text logits versus six full descents. It
changes gradient variance. Evaluate every depth on **all** held rows.

Validate at 0, 500, 2k, 5k, 10k, 20k, 30k, 40k, 50k and 60k.
Stop at 10k if both 5k and 10k have under 80% token recovery from
64 or both have a lead under ten points at 128 over whole-packet
replacement. Stop at 30k if the 256 lead remains below ten points
at 20k and 30k. A stopped trajectory is negative. If training time
reaches 4,200 seconds at an earlier 1,000-step boundary, save and
test that prefix as budget-limited and inconclusive. No checkpoint
selection. Stop on failed controls, nonfinite values, disagreement
or commands over 90 minutes.

## Measurement and decision

Save actual little-endian FP16 bytes for each node. Decode with only
the starting packets, frozen evaluation weights and depth. Never
reinsert a child on the way down. Replace the whole packet or either
slot from half a panel away. Report bits per token, ID accuracy, exact
eight-ID leaves, exact spans, exact 256-ID blocks, position effects,
frequent versus remaining tokens (top 100 training IDs), and packet
collisions. At each descent compare the predicted child to its actual
sibling pair by cosine on concatenated slots. Compare one-step with
full free descent. Report the difference between Trained and Copied
at each depth and against shorter packets with 5,000 paired bootstrap
resamples of complete 256-ID blocks, seed 2791.

For success require at least 90% token accuracy from 256, within
ten points of the F263 four-packet reference on these rows, at
least 30 points over donor at all depths and at least 95% from
64 after training. Require positive paired lower bounds over the
untrained 256 root and every single-subtree shortcut. These are
detail criteria only. Report partial progress and exact-span
failures even if accuracy passes.

Check identical old outputs and packet bytes against an unmodified
F263 model on the **same card**, plus at least 95% accuracy on the
archived 64-ID subset. Record any deviations from the 4090 archive.
Verify gradients from the deepest root, fresh updates, suffix
isolation, swapped donors, packet round trips and the loss layout.
Require a fresh replay of the saved bytes without encoder caches,
exact decoder choices and downward packets, matching re-encodings,
an independent loss reduction within 1e−5 bits, and a CPU recount
of schedule, damaged paths, metrics and decision.
