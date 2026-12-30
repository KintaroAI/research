# F433 · Can we train the recursive reader more cheaply?

[F420](../00420-recsa-adapt/README.md) needed 187.5 seconds on the
3090 for 800 updates against 9.6 for Dense. [F423](../00423-recsa-kernel/README.md)
fused only inference. Keep its exact forward, save only eight
selected parent addresses per level, and recompute the normalized
weights and gradients on those paths during the backward pass.
Keep summary construction in PyTorch and stop gradients at hard
selection. Count memory for parameters, activations and optimizer
as well as speed. Atomic sums can change rounding.

Before admission compare the continuous derivative with plain
autograd through identical saved paths for random independent
inputs at 64, 65, 1,024 and 4,096 tokens. Include partial final
groups, future edits, duplicated keys, a causally masked loss,
BF16 values and full FP32. Require relative L2 discrepancies in
the FP32 forward and all three gradient vectors below .0001.
Check BF16 below .005 on derivatives and stored output. Exercise
the learned pooler, unopened summaries, real data and a
disposable optimizer step. Recheck a full F420 block of four
examples on the eager path, including the initial loss within
.001 nats. Confirm boundaries for the decision and estimator.

Run 800 continuation updates with F420's Learned schedule on the
same GPU and batches from F258. Record elapsed training time,
peak allocated memory, validation at 0, 100, 400 and 800, and
terminal language loss and edited names. Score both endpoints
through the original F420 evaluator. Require validation losses
within .05 bits of F420 at every check, terminal language loss
within .02 bits and paired win count within 5% of F420. With
those joint tolerances require at least twice F420's end-to-end
training speed and at least 30% less peak memory. Exclude
validation and saving as in F420. Warm the kernels, report
compilation separately and keep the GPU otherwise free during
training. Run a second matched training pass if the first
passes the joint tolerances. Require both to pass, with mixed
verdicts inconclusive. Compare with F420 Dense only for context.

Stop on failed gates, nonfinite training, validation above four
bits, audit disagreement or deadline. Reload and independently
verify all checkpoints in a fresh process, then recount scores,
speed, memory and outcomes on CPU. Treat these as engineering
checks, not independent evidence about which model is better.
