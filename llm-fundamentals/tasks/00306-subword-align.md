# F318 · Can paired examples carry edits across changing readers?

[F317](../00317-subword-borrow/README.md) tested direct reuse
of F259 changes after recursive training. Try a single linear
translation learned from unrelated, paired fragments. Can two
frozen readers exchange an edit to a noun they never demonstrated
to the translator? Can the same map reopen old sentences?

## Fixed interface

Use the 3090, F259 Mean as sender and F296 Uniform as primary
recipient. Include Freeze as a secondary recipient. Freeze all
model weights. Require successful private edits on both sides
as measured by F317, and match all F317 input packets,
reference predictions, unmodified readbacks and borrowed
direct packets and outputs before testing a map.

Build **16,384** aligned pairs. Draw 32,768 start indices
without replacement from the [F257](../00257-subword-corpus/README.md)
training ID stream with NumPy default_rng seed 3181. Keep the
first 16,384 distinct eight-ID spans that contain none of the
twenty space-prefixed noun IDs in [F288](../00288-subword-edits/README.md).
Require zero full-string matches to both reference and test.
Familiar names and surrounding words are allowed. Some spans
can cross document boundaries. Do not inspect any saved predictions
to choose these examples. Both writers encode the same eight IDs.
Only their stored FP16 packets are given to the fit, in matching
order. Neither side receives target words or labels. This is paired
supervision across versions of an encoder with shared initialization.
Both networks themselves have seen the words during earlier training.

Flatten the two 256-wide slots in order. Work in FP64. Center
the N × 512 matrices X and Y separately on the first N anchors.
Use N = 256, 2,048 and 16,384. For each size learn

    A = solve(Xᵀ X + (0.01 N / 512) I, Xᵀ Y)
    b = mean(new) − mean(old) A

Store A then b as little-endian FP32, 1,050,624 bytes per map.
Reload them for all predictions. **Full**, N = 16,384, is
primary. Include these controls at 16,384.

* Rotate target rows by one before solving to break pairing.
* Use the orthogonal map U Vᵀ from the thin singular value
  decomposition of Xᵀ Y = U S Vᵀ, with the same mean correction.
  Signs and reflections are allowed.
* Use the F317 untranslated readings and the recipient's
  private edit, also the old writer's own text as a ceiling
  on a route through literal decoding with the original reader.

## Two distinct operations

1. **Borrow a direction.** Form each of F288's 40 directed
   target-minus-source changes from the 64 old reference pairs.
   Map the difference by A alone. Add it to the recipient's
   newly encoded evaluation source. Preserve its scale.
   Compare with mapping the old inverse and unrelated direction.
   Score every one of the 2,560 cases. An exact hit requires
   the intended noun and all seven surrounding IDs.
2. **Read an old message.** Map a stored sender evaluation
   source with A and b. Use no newly encoded source for this
   read. Score all eight IDs, full recovery and the noun slot.

In both operations normalize each resulting slot and round it
to FP16 before invoking the unchanged recipient decoder. Use
no reference target in the decoder. All tools and evaluation
cases remain open probes. Keep the closed exam sealed.

## Decision and controls

For Full to demonstrate useful edit translation into Uniform,
require at least 75% exact and at least 25 points gain over
untranslated, rotated, inverse and unrelated, each with positive
95% lower bounds. Also require a paired lower bound above
−5 points versus its own private direct edit. Keep these five
contrasts and F288's 5,000 paired crossed resamples. A separate
readability screen requires at least 90% whole and 95% noun
accuracy at both positions plus positive paired lower bounds
in whole-sentence accuracy over untranslated and rotated.
Report per-position, per-name, non-noun damage, edit cosine
and both screens for every size and reader. Do not replace
the primary when an alternative fares better.

Bind all source hashes, explicitly verify the noun holdout and
anchors, recompute F317 qualification on the same device,
check known affine changes, normals, shuffled and rank-deficient
controls. Require physical file reload, ordered source erasure,
fresh repeat of packet choices, an independent CPU audit of
solutions, controls, packet projection, comparisons and gates.
Block if prerequisites fail. Stop on nonfinite outputs, changed
inputs, uncovered controls, disagreement or a command exceeding
30 minutes. These results cover one start and exact subword IDs.
