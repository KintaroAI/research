# F679 · Can S4 restore three usable summaries directly?

**In progress** · [Plan](../tasks/00667-s4-objectives.md) · [Campaign](../../S4_EXPANSION.md)

On the same training draws, what do ordered child reconstruction, shared-position agreement and masking before writing contribute?

Freeze F321 Random and the F678 role probe. Write three overlapping eight-ID children into one 1,024-byte FP16 parent. Expand that parent alone into all three children before decoding. No text path or original children at inference. Use the RTX 3090.

## Matched comparison

Train on F257 TinyStories training IDs only. Seed 679, draw 12,000 batches of 96 uniform 16-ID spans with replacement. No synthetic role training of the parent. Use identical starts and weights per arm. Initialize a residual encoder over all six child slots around the two outer summaries, apply the fixed F321 binary compression, then apply the fixed binary expansion with a learned residual over both endpoints predicting all six slots. Initialize its middle prediction as the inner slot join. Both residual networks have one hidden layer of width 1,024. Train them jointly with AdamW, peak 0.0003, 300 warmup steps, cosine decay to 0.00003, gradient clipping at 1 and weight decay 0.01. Inspect at 500, 3,000, 6,000 and 12,000 on a separate 512-example pilot. Use final weights. Stop an arm if nonfinite.

* R minimizes mean cosine distance to six frozen ordered slot targets.
* RC adds 0.05 times mean Jensen–Shannon divergence between the two decoded distributions for each shared position at temperature two.
* RP trains on half intact, one quarter missing the middle, one eighth each missing left or right. Remove the child before the parent writer. Targets stay intact for the loss.
* RCP adds the same agreement to RP. Compare each addition with and without the other.

Reopen one parent per case. Decode each reconstructed child independently and average softmax probabilities at shared positions at temperature one. Log wrong agreement, clashes, all three windows exact, each window, merged passage, per-child cosine and margin to another slot. Include original children and the F678 native binary join and rewrite controls. Test masking invariance with poisoned omitted inputs, damage an intact parent by exchanging records and verify the original reader again.

## Open evaluation

Use IDs 96–111 from the first 4,096 of F348's 8,192 open study stories in arrival order after the 512 pilot documents. One row per story. Flag exact matches of the entire passage and of the middle in F257 training. Hold the second 4,096 stories and F678 confirmation pairs for later. Cross-check with F678 study transfers. Familiar names in new pairs are primary. Interpret shifted grammar only as a probe limitation. Report paired differences by story and by unordered actor pair where relevant. These intervals condition on one fit.

Require at least 95% exact natural middle windows, ordered triples and merged passages, and familiar role accuracy within five percentage points of original. Check intact and missing-middle separately, including roles conditional on exact passages. The joint goal requires both settings. Count unobserved four-ID edge guesses separately and exclude them from the pass criterion. Score relative gains even if the candidate fails. A stronger diagnosis can follow a negative result. This experiment tests preservation, not storage savings, general semantics or search. Cap at 50 minutes.
