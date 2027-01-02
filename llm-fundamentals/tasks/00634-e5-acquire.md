# F646 · Does a longer fit teach four slots to carry both directions?

[F643](../00643-e5-continue/README.md) stopped after 128 updates with
34/64 exact matches and two complete panels on the training examples.
Keep that stop. This is a new **acquisition study**. The only change
is the number of optimizer steps. No transfer study is authorized by
success here alone. One RTX 3090, 25 minutes.

## Admission

Use exactly the F643 cached teacher states with the F627 training vectors
and seed-630 projection. Require the same archived input hashes, Qwen
revision and class counts. Reproduce the independent training-only
reference. Verify the frozen teacher's top two choices and scores on
the 32 events under both training questions by direct token inference
and by cached unembedding. Require 64/64 correct and zero correct when
given the actor-reversed address. Check panel and tie scoring with
synthetic fixtures. Confirm the same eight pair identities, four distinct
requests per role and pair, one color, and distinct unused colors for
diagnostics. Never optimize from gold or access evaluation continuations.

Repeat F643 initialization and 128 updates, measuring 0 and 128.
Require the same training loss within 1e−5, exact agreement counts,
panel scores and verb-by-role cells, nonzero finite gradients and a
frozen reader. Save the model and AdamW state to resume this single
trajectory without repeating the 128 updates. Verify the checkpoint
reload before proceeding. Any discrepancy stops the comparison.

## Test

Extend to 256, 512, 768 and 1,024 updates. One identical batch of 32
events with the same alternating training questions, exact training
KL objective, learning rate, clipping and full reader distribution.
No model selection or changes to the teacher, optimizer or schedule.
Freeze outputs at each checkpoint. Report teacher agreement, exact
owner accuracy, both roles, verb × role, complete panels, reversal
pairs and ties. Record row-level decisions and the top two logits
at every point. Recompute final decisions on reload. Compare with a
collapsed-order read that reuses the first actor order for the second.
An exact teacher and a valid readout must give zero complete panels
under this control.

Use the original gate at each checkpoint. Require at least 48/64
exact matches, at least 9/16 in each verb × role cell, one complete
panel or more and lower loss than initialization. Report the first
observed crossing. The test **passes** only if the last two checkpoints
both pass and beat the collapsed order in panel count. A single
crossing is unstable. Stop before any larger run if acquisition fails.

Diagnostic only, ask the two training questions on the same eight
name pairs using the seven unused colors, all 448 requests from the
F627 training bank. No answers from this diagnostic enter training.
Report the same accuracy and counts for each color separately and
pooled at the fixed checkpoints. The adapter's input normalization
uses the complete original training bank. This is a measure of color
sensitivity within familiar pairs. It cannot establish transfer to
new actors, new question forms or free text. The closed exam stays sealed.
