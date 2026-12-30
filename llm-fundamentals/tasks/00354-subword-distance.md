# F366 · Practice prediction over a missing interval

[F359](../00359-subword-ordering/README.md) found a large drop in
ordering across interruptions. Start three continuations from
[F354 Split](../00354-subword-relative/README.md), with identical
teacher and writer weights. Test whether removing local continuity
during practice changes the model's ability to recover order. Keep
all secondary scores even if the tradeoff fails.

## Vary only the training distance

Choose 262,144 distinct starting positions on F257 training text,
PCG64 seed 3661. Sample whole 112-ID windows uniformly, rejecting
every window containing a newline in any subword. This prevents
training across a story boundary in just one condition. Unrelated
windows may still overlap. Use the original F354 student and
teacher code, reconstruction target, ordered binary choice, EMA,
AdamW, clip, warmup and cosine learning rate. Give each arm fresh
optimizer state, 8,192 updates and 32 records per update.

Always practice reconstruction on the same middle 64 IDs, positions
25–88 (one-based), replacing eight randomly chosen positions by
uniform IDs with seed 3662. Predict and match on four separately
encoded clean spans of 16. Let their zero-based starts be

* **Near**. 24, 40, 56 and 72. All adjacent.
* **Far**. 0, 32, 64 and 96. Omit 16 subwords at each junction.
* **Blend**. Sixteen examples in every minibatch use Near and
  sixteen use Far, randomly assigned with seed 3663.

Both arrangements center on the same point. No distance or story
ID enters the model. Keep all the F354 gradients. Near and Far
sample different words from the same stories. Far has access to
more distinct clean subwords per story when the reconstruction
target is included. This comparison addresses the practical choice
of training diet, not an exact intervention on word content.

## Frozen evaluation

Use the three F359 panels and ranking formulas. Evaluate all four
checkpoints with student-only targets and with teacher targets.
Student-only is primary since the earlier controls found it similar
and it needs only one stored representation. The panels do not
select a checkpoint. Also test gaps of 8 and 32 at the original
F359 starting position. These use different positions from the
same 8,192 windows. Include the F359 displaced-query and mean
controls for Blend. Record correct order, directed links and
precedence, scored for all 24 orders per case, and the F354 two-choice
accuracy, root survival, original backward compatibility, eight-way
recognition and two word panels.

**Primary**. On the gap-16 panel require Blend to reach 10% exact
order, 30% of directed links and three points more exact order
than Near. Require positive paired 95% lower bounds over Near and
the starting Split on exact orders, with the same 5,000 story draws
as F359. In addition require at least 45% touching exact order and
85% entire fresh 64-ID roots correct. Apply the same screens separately
to Far. If the separated screen passes but the contiguous one fails,
report both parts and the primary miss. An interval-only miss gives
inconclusive. This is an adaptive open test, with one starting model.

## Check the mechanism

Match the underlying F354 weights, validation and training code
and reproduce F359 Split scores and fragment assignments. Check
every source offset for boundaries, the second copy of the draws,
both kinds of child spacing, equal reconstructed pieces and the
balanced Blend. Verify no hidden gap enters the directional path
by perturbing omitted tokens. Rehearse a zero and nonzero step with
the moving teacher and test decision thresholds.

As in F354, stop a fit if token recovery is below 90% at both
2,048 and 4,096 updates. Reject nonfinite results, failed controls,
stopped arms or any stage over 120 minutes. Reopen all final
checkpoints, rerun the complete panels and check results and training
logs independently on CPU. No closed exam, extra seeds or peeking
at intermediate report orders to tune the weights.
