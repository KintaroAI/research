# F173 · Can Cycle or Butterfly catch Dense in the same training time?

**29 December 2026** · [F166](../00166-channel-stories/README.md) · [Compact controls](../00167-channel-budget/README.md)

At width 2,048, Cycle and Butterfly improved validation error faster at
first but stopped with worse open report scores at 20k updates. Test
the owner's equal-time follow-up on the same RTX 4090. Use F166 Dense
as the paired control on seeds 1461 and 1462. Verify the recorded
weights, sources, scores, schedules and device. Reuse the observed
742.783 and 743.952 s (full precision from records). Historical timing
can drift. Check the observed update rates against F166. No additional
widths, model changes, hyperparameter sweep or closed exam.

## Allocation

Train four fresh models in order Cycle, Butterfly then Butterfly, Cycle.
Reset to the F166 seeds and optimizer. Old final weights lack moments
and had already finished annealing. Keep four layers, normalized Q/K,
full causal Flash attention, 64-wide heads, fourfold GeLU, 4 × 512
input bytes and the F166 CUDA graph including AdamW and clipping.
Extend the identical seeded permutation of 3.2M training rows without
replacement. Check each initial signature and first 20k batch IDs.
No report-driven choice. Every new target is predicted before learning.

Match synchronized training loop seconds excluding evaluation, setup
and I/O, within 0.1% on each fit. Let throughput determine actual steps
(roughly 77,900 Cycle and 47,800 Butterfly). Use F166's first 1,000
update ramp to 0.0003, hold to 70% of the time budget, then cosine
to 0.00003. Estimate fractional time inside each block from elapsed
time per update so far, clamped to the deadline. The first 500 rates
are the original warmup. Synchronize at 500, 1k, 2k and every 2k
updates, shortening blocks near the time limit. Record durations and
all rates. End on the first block reaching the budget. Cap at 100k
steps. Evaluate the same 131,072 validation targets at zero, each
of those regular milestones and the end. Log both top-1 error and
bits per byte. Check the 20k point as an intermediate observation.
Repeating the old 20k anneal would disadvantage the longer runs.
The revised horizon and extra examples are both part of this policy.

## Admission and stopping

Recheck open streams, overlaps, shift and hashes with F166. Validate
exact Dense identities and competence (below 1.5 bits/byte both seeds).
Require zero errors including draw prefixes and reader provenance.
Check perfect, wrong and uniform predictions on 2,048 real targets.
Use F166 real-batch qualification on the two live designs, including
first-to-last influence above zero, suffix effects at most 1e-5,
the eight-step eager/graph checks including zero rate and a loss
decrease after 16 repeated updates. Discard these models. Verify clock
and rates on synthetic slow and fast traces before launch. Requalify
if the input, runtime, scoring or model changes. No fits on failed setup.

Retain F166 stops for nonfinite results, loss above training bigram
at 6k and two successive regressions over 0.5 bits after 2k. Allow
up to 55 minutes of measured main training. Any failed, missing or
unmatched run leaves that comparison inconclusive. Retain partial data.

## Decision

Use final open report loss on 1,048,576 target bytes, compared separately
with Dense for each design. Apply F166's +0.05 bits/byte margin to both
starts. Both within passes, neither fails, split is inconclusive.
Reserve a claim of lower loss for both paired differences below zero.
Also report top-1 error, time to the first measured validation error
at or below 25%, update counts, targets, and the original 20k scores.
Check every held score from saved weights with independent FP64 log
scoring (exact top-1 counts and 1e-5 tolerance including position
means), direct prefix logits, traces and schedules. Publish elapsed-time
curves and the original four fixed-prompt continuations at temperature
0.8, new draws matched to F166. No claim about story coherence from
byte prediction. Two seeds and one GPU do not establish scaling in
general or superiority over an optimized narrower Dense model.
