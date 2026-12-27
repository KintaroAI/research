# 00041 · A tree after continued learning

**2026-12-27** · [F00054](../00054-tree-after-learning/README.md)

Does a second Transformer still help after continued learning when a
single Transformer can consult the same frozen count tree? Test the final
F00053 models on CPU, separately for the Shakespeare then TinyStories (SG)
and reverse (GS) histories. Freeze all parameters. Use only the original
four open F00053 tests. No additional observations, training or tuning.

## Give both systems the same memory

Use the pooled F00048 counts with the F00049 rule unchanged. The tree
uses up to eight preceding characters. At each ending the parent weight
is eight times the number of distinct observed answers. Do not add counts
from continued learning or the probes.

Take F00053's final **Fixed Live** model as the single predictor and the
final **Winner** pair as the two-predictor system. Reproduce their native
byte scores on every full test using the original causal weighting and
row order. Match the F00053 means within 0.00001 bits per target. Keep
native scores as controls. For the matched comparison renormalize each
Transformer's logits over lowercase letters and space. Recompute Winner's
causal mixture using those probabilities, with the same initial belief
and update timing as the original. Avoid giving either system source IDs,
boundaries between sources or any current answer before prediction.

Score these five 27-character systems at identical positions.

1. The frozen cautious tree.
2. Fixed Live alone.
3. Winner alone, combining its two predictions.
4. **Tree + single.** Give the tree 75% probability weight and Fixed Live 25%.
5. **Tree + pair.** Give the same tree 75% and the combined Winner forecast 25%.

Use F00052's fixed probability mixture throughout. Never average log losses.
Keep F00053's real input rows. Within each row, skip the first seven
targets for all tree comparisons, so each scored target has at least eight
actual preceding inputs. Preserve the original Transformer positions. Early
observations can inform later causal weights even when excluded from the
matched averages. Never form a prediction window by joining separate rows.
Report both alphabets on full rows and on the matched positions for each
neural control. Reset beliefs at the start of each separate probe.

## Decision and checks

Report mean bits per character on each probe and the equal-weight mean
of the four probes in each direction. Require Tree + pair to save at least
0.01 against Tree + single in **each** direction with no individual probe
cost above 0.02. Separately, to recommend either mixture over the tree alone,
require it to save at least 0.02 in both means with no probe cost above
0.02. Compare the gap before and after adding the tree. Report all failures,
prediction storage and reads. No mixing-weight search.

Check archive and checkpoint identities, row alignment and coverage,
causality, probability normalization and native agreement before drawing
conclusions. Stop at any failed identity, alignment, numerical or causality
check. Otherwise complete all four probes in both directions. Independently
check probabilities, mixture arithmetic and the scoring masks.

The tree carries an additional copy of information from both original
training texts. The two neural systems had different learning histories.
The comparison concerns their final predictive utility with this memory,
and does not isolate the effect of adding one forward pass at inference.
These are open probes of familiar sources.
