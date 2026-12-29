# F156 · Do normalized queries and keys sustain learning?

[Short test](../00151-qk-scale/README.md) · [Plain comparison](../00149-story-rate/README.md)

Use the F149 protocol with just one change. Scale every head's
64-component query and key to unit RMS, epsilon 1e-6, computed
in FP32 before converting back to the projection dtype. Do so
before averaging any blocks. Leave values unchanged. Do not
change the number of parameters. Apply the same operation at
every layer, for both readers and any controls. Retain the 1/8
dot product scale and all masks, including empty slots. See
[F151](00139-qk-scale.md) for the reasoning. Scaling a vector
costs O(64) per head and token. The T log T bound for Cross at
fixed width is unchanged. Charge all additional work to timing.

## Primary question

Does the F151 rescue persist for 100k steps and two starts?
Can Cross learn stories at competitive loss and speed when the
full model stays healthy? Preserve the F149 data preparation,
source files, 4090, initial weights, AdamW, permutations, held
rows, 0.0003 peak rate and all evaluation schedules exactly as
in [F149](00137-story-rate.md) and [F146](00134-story-depth.md).
Run from scratch in the same order. Report Dense and Cross for
each seed separately. Check both readers against the same original
validation loss floor of 1.5 bits/byte. A regression of at least
0.5 after dropping to 1.5 or lower counts as collapse. For a
healthy pair both readers must avoid that regression and finish
at or below 1.5 on both validation and report. Require two healthy
starts before a sustained learning claim. The F149 plain run
stopped after a failed first pair. Compare changes against that
start only. This does not independently confirm the failure rate.

Keep the original +0.05 bits/byte margin separately at equal data
and at the last jointly valid minute up to six. Report throughput,
peak allocation, time to the first validation point at 1.5 or
better, block edge loss, erasure and sample quality. Keep the same
paired intervals, report targets, temperature, sampling seeds,
prompts and end conditions. Inspect all eight completions per
reader and start without rerolls. No rating of semantic equivalence
based on byte scores alone. Use only the open corpus.

## Qualification and budget

Require the registered F151 recommendation and reproduce its
decision from verified evidence. Use a new preflight. Recheck
the actual input stream, overlap, oracle and wrong targets, the
six graph paths, rates, initializations and prefixes as in F149.
Additionally compare the normalized FP64 attention to the explicit
version on a real input and verify an intervention against plain
attention. Check that the final weights load with the same
normalization for evaluation, erasure and generation. Require
all these checks again for a different context length or device.

Stop before learning if any setup requirement fails. Stop on
nonfinite updates, on a 10k loss above the bigram, or after an
unstable pair. Do not use unstable models in later tests. If both
primary starts are healthy, include Exact, Tree, Local and Small
controls in order in complete pairs as time permits. Assess the
value of summaries only under the same F149 rule. Cross must beat
Local on both starts and lose at least 0.005 bits/byte on both
under erasure. For any new pair, reserve a 10% margin over its
timing estimate and stop scheduling before 11:18 UTC. Reserve
time for the frozen name probe and publication. Record omissions.

## Concrete controls · 29 December 2026

F151 passed its recommendation. Use this 2,048-byte plan if F154
has an unstable primary pair. F157 reuses the same mechanism at
8,192 bytes because of the sustained loss and gradient growth on
both F149 readers in the first pair and the poor early F154 Dense
loss at 20k (1.49). F157 does not need to wait on F156.

Check the embedded setup hash and compare the F151 verified
verdict with its independent recalculation. Keep all 12 F149 setup rules,
including the historical same-schedule evidence. Verify the
normalizer against a second formula inside full softmax attention
on both models in FP64 at the native length. Require logit errors
under 1e-7. Compare with the same unnormalized models (require a
logit change over 0.001 on each). Compare sequential decoding to
padded parallel scoring over at least 385 real bytes, crossing
several block boundaries, at FP64 absolute tolerance 1e-7. Verify
all six initializations match. Check code identities, optimizer and
rate schedule before every run. Log whether normalization is active
because the raw checkpoints have identical shapes. Require exact
F151 normalization for the two primary models and a real BF16
bound at most 8.2 across all heads on a batch, including older
averages. Changes to values, nonfinite data or a broken measurement
stop the test. Keep all source and normalized loader code with the
result. Verify the cached samples and independently reconstruct
attention at native capacity. Record both favorable and adverse
evidence.
