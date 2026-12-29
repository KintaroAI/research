# F149 · Matched TinyStories with a lower peak rate

**29 December 2026.** [F146](../00146-story-depth/README.md) ran
with a sustained peak rate of 0.0015. Dense started well but collapsed.
Cross also lost ground. Test **one fifth the rate** on both unchanged
architectures, starting from the same weights and the same order of
1,638,400,000 bytes per start. Require a useful full Transformer before
interpreting a relative gain. Only proceed with this rate if both low
[F148](../00148-rate-check/README.md) controls qualify.

## Comparison and measures

Retain [F146's registered design](00134-story-depth.md), including its
two starts 1461 and 1462, primary order, optimizer, fixed 2,048-byte
capacity, batch eight, input permutation, evaluation, equal-time
snapshot protocol, absolute 0.05 bits/byte margin and all eight prompts
at temperature 0.8. Change only the learning rate schedule. Linearly
ramp to 0.0003 in 1,000 updates, hold to 70k, then cosine to 0.00003
at 100k. Use FP64 to construct the schedule and FP32 on the GPU.
Start each model from scratch. Do not continue any earlier fits.
Use the 4090, BF16 Flash attention and F144 capture. Check source,
data and schedule independently. No per-model tuning.

Use 100,000 updates as primary and the last jointly eligible
minute up to six as the time control. Interleave Dense and Cross
in swapped order on start two. If the exact reader reaches 1.5
bits/byte, report any later validation regression of at least 0.50
as a collapse. Require both models to finish within 1.5 bits/byte
on validation and report and avoid collapse to call them stable.
Assess closeness at both budgets only on stable pairs. Use paired
block intervals for text, report each start separately, include
the complete generations and inspect named characters, plot
consistency and prompt following. Intervals reuse the F146 report
split. This is an optimization follow-up on open data, not an
independent replication. Do not use the closed exam.

If the first pair is stable, after the second pair train controls
in this order, each at both starts if time permits. Exact gives
Cross full causal attention without changing any learned shape.
Tree gives Dense pooled history. Local removes summaries during
training. Small reduces the width of full attention to 192.
Compare all at the same data and charge actual time and memory.
Do not credit the hierarchy with language quality unless both
Cross starts beat Local, and erasing history from Cross worsens
both by at least .005 bits/byte (five times F143's observed change).
Use the post hoc F146 first-layer attention probe on all final
models and clock snapshots. Record both wins and failures.

## Checks and stop

Before admission, repeat the nine F146 setup checks on the actual
4090 and all six readers at the lower rate. Independently compare
all 100,000 rates with the specified formula, and verify the F148
rate matches the first 20,000. Verify identical data and draw
hashes to F146. Inspect all accepted F148 low-rate arms using its
saved evidence. Require 20k losses at most 1.5 on both splits,
within 0.05 on the report set, and no more than 0.10 validation
regression after 6k, as specified there.

Stop immediately on upstream failures, nonfinite values, or a
10k validation loss worse than the registered bigram. End the
longer comparison after a completed unstable primary pair. Do
not spend the control budget on a collapsed baseline. Accept
no claim about a missing arm. Start a control pair only if
its estimated cost based on the training measurements fits before
11:28 UTC. Allow time for verification and reporting by 12:01 UTC.
Use the same setup and inputs if resuming. Retain checkpoints,
all raw observations and generated samples in the data folder.
