# F199 · Can a deterministic update reproduce the same weights?

**29 December 2026** · [F196](00184-branch-cost.md) · [Study](../../TREE_RESEARCH.md)

F196's one-step weight disagreement exceeded 2% for the unmodified
Dense control and for Key, despite zero loss differences. Diagnose
nondeterministic reductions by repeating **eager vs eager** with
identical weights, inputs, optimizer and rate in the ordinary
configuration. Record relative gap, parameter displacement and
loss on the original 15 arm and shape combinations. Also repeat
one eager step twice with deterministic kernels. No performance
claims from the diagnostic.

Use the exact F196 design again with deterministic algorithms
enabled for both eager and captured updates, including the timers.
Use CUBLAS_WORKSPACE_CONFIG=:4096:8 for all deterministic jobs.
Keep the same thresholds and all five arms, step checks, approximations
and probes. Require the two deterministic eager executions to agree
within 2% too. No tuning of replay thresholds. If we cannot capture
a deterministic graph or the gate fails, stop and report. Report
whether enforced determinism changes the conditions for a training
test. Do not use the deterministic ratios to claim nondeterministic
speed. Use identical GPU, shapes, cost accounting, 1.25× gate and
20-minute command limits as F196. No closed exam.
