# F164 · Which layers need intact attention in frozen Dense?

**29 December 2026** · [F162](../00162-name-landmarks/README.md) · [F163](../00163-prefix-keys/README.md)

F162 retained most medium-distance names yet lost 0.41 and
1.22 validation bits per byte. Four initial positions barely
changed those preliminary losses in F163. Test whether that cost
is concentrated at one layer or distributed across layers.

## Protocol and gates

Use the two frozen normalized F156 Dense checkpoints with the
same F162 verified inputs and 3090. Compare every one of the 16
binary choices across four layers. F uses the original full causal
attention. C uses the exact Capitals mask of F162, shared across
all restricted layers. Keep the same sequence positions, full
channel projections and all weights. This localizes sensitivity
in an existing model. Any pattern retaining a full layer still has
quadratic attention. No training or sealed exam.

Before comparing require verified F162 weights, inputs, masks,
validation bytes and healthy original controls. Confirm equivalent
selection and budget as F162. Check all patterns against explicit
FP64 attention on the first complete validation row on each start,
with the correct masks applied in order. Require logit difference
below 1e-7, causal suffix edits within 1e-6, at least 24/32 nearby
pilot names and agreement of two independent name scorers within
1e-8. Test validation on oracle and wrong labels.

Score all 524,288 open validation targets, batch eight in FP32,
using both the native cross entropy and FP64 direct log-sum-exp
on all logits. Require agreement to 2e-6 absolute plus relative.
Reproduce F162 full and all-C validation loss within 0.00001 on
each start. Score both variants of all 128 F158 pairs at 256–511
and all 128 at 640+ using the F162 candidate protocol. Reproduce
both endpoint counts. Verify scores by independent readback.
Stop for a failed prerequisite, nonfinite scores, OOM or over
ten minutes combined compute, excluding admission and topic tests.

## Decision

Report every combination. The primary test restores only one
full layer to CCCC. A single shared layer is sufficient for this
diagnostic only if the same layer on both starts puts validation
within +0.05 of FFFF and keeps at least 75% of its primary
(256–511) paired name count. For each layer also test the cost of
restricting it alone in FFFF. Describe the fewest full layers
and any common positions passing those two requirements, with no
statistical selection claim. If none of the hybrids pass, report
that directly. For each layer average the change in validation
loss from replacing F with C over all eight settings of the other
layers. A large effect in only a few combinations matters for
interpretation. This repeated open-set analysis is exploratory.
