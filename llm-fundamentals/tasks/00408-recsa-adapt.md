# F420 · Can the language model adapt to the attention tree?

[F415](../00415-recsa-pool/README.md) changes the attention operator
inside the frozen F258 Transformer. A better summary may still leave
the main model expecting dense activations. Test stage two of
[RecSA](https://arxiv.org/html/2611.07232v1) §3.4. Let the language
model learn while its summarization rule stays fixed.

## Matched continuations

Start all readers from the same F258 checkpoint. Update their
backbones only. Use the same ordered subwords, optimizer, projection,
initial learning rate, number of tokens and evaluation panel.

* **Dense** continues with unmodified full attention.
* **Mean** uses F415's average key and value tree in all layers.
* **Learned** uses the distilled F415 keys, frozen, with average values.
* **Latest** uses the mean tree but always opens the most recent
  subtrees. The later layers can still use old summaries.

Repeat the eight-way tree with eight selected branches including
the current one. Use F415's local rotations and prefix partition.
Backpropagate through all attended summaries and exact entries.
Do not differentiate top-k decisions. Keep the extra embedding rows
fixed. Supervise next-token prediction only. No name addresses or
probe data during training. These are additional exposures to the F257
training split previously used by F258. Reuse of open report material
makes this development evidence.

Use 800 updates of four 1,024-token rows from a permutation of the
complete shifted training rows with seed 4201. Match the RecSA update
count and schedule shape. Use AdamW with no decay, betas .9 and
.95, global clip 1, 40 steps of linear warmup to F258's terminal
rate .00005 and a linear fall to 1/120 of peak in the final 120
steps. This uses our reader's learning scale. FP32 parameters and
rotations, BF16 autocast projections as in F415. Log all updates.
Save at 100, 400, and 800, checking 16 validation windows at each
and at zero. Do not select a model on these curves.

## Decision and controls

Test each terminal model on the same 512 paired name edits and
65,536 open report targets as F415. Reuse the registered primary
test. Learned must reach at least 90% of concurrent Dense wins,
80, 80 and 128 strict wins by band and within .02 bits of Dense.
For adaptation itself require at least .02 bits of improvement
over frozen Learned with a strictly positive lower 95% paired
bound, without losing more than 1% of pairs. A point miss fails.
A bound miss alone is inconclusive. Report any evidence of
overfitting relative to continued Dense. Compare Learned with
Mean and Latest using the F415 margins as secondary diagnostics.
Report the change in cues visible to any head, training time,
token throughput and peak GPU allocation per arm. Equal training
tokens need not take equal time. Use F415 paired bootstrap draws.

Require the F415 reader, distiller and arrays to match. Recover
the three dense bands and bits. Repeat prefix, full-opening and
future-edit tests, compare each arm to its archived zero-update
predictions on a fixed sample from all bands, confirm that actual
gradients reach children of unopened groups, check trainable and
frozen variables after a disposable step and verify the learning
schedule. No training-state carryover. Stop on failed controls,
a nonfinite value, validation above four bits (almost double the
dense reference), verification failure or deadline. Reload
terminal states for full replay and independently recount the
metrics, split sizes and decision on CPU.
