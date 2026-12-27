# 00084 · Can a generated examination tell us which learner to keep?

**2026-12-27 · [F96](../00096-early-branch/README.md)**

Test a self-generated retention check at 16, 32, 64 and 128 completed updates after a
fork. [F94](../00094-dream-check/README.md) saw damage after 512 updates. Our target
is the actual benefit of preserving the parent on a first return. A useful backup may
receive little probability, so include [task 83](00083-return-access.md)'s access check.

## Stream and controls

Recover F64 Winner seed 2701 SG from its paired start and verify exact endpoint weights,
optimizer, choices and per-excerpt losses. Recompute its actual forecast prior from the
pre-update losses. Continue the gate and this prior. Use F87's 512 H excerpts (permutation
2703) plain, a/e exchanged, and i/o exchanged. Also take a separate control from 1,024
updates before the F64 endpoint and continue on its remaining 512 fresh Shakespeare
excerpts alone. This control has less pretraining and is diagnostic. In each case
finish with F89's first fresh G excerpt before any return practice. The same single
128-target return is shared across times and arms. Keep the closed exam sealed.

Use ordinary Winner learning, a permanent backup at the F81 alarm, a temporary backup
at that same alarm and a scheduled temporary backup. Allow one fork per path. Check
each schedule independently at phases 0 (primary) and 64 modulo 512 of the continuing
paired observation counter, first eligible crossing only. Count misses. No IDs or
boundary cues. Choose by the last four completed errors as in F82. Freeze that learner
and its optimizer, continuing its exact trainable copy in the original competition
against the other learner. A frozen backup votes but cannot claim updates. Verify
bitwise equality of the two moving paths with ordinary learning. Carry forecast mass,
splitting the selected share equally at the fork. Training uses no replay.

## One decision rule

At fork generate F94 passages from both pre-copy models, seed 2915, 64 × 128 targets
each, for scoring only. At every clock measure the loss penalty of removing the parent
on each generator with equal family priors, and removing the copy on the last 16 incoming
excerpts using pre-update predictions and the carried prior at the start of those 16.
Use actual two-way removal and report sensitivity to fixed-router substitution. Record
both sibling ablations, standalone and joint scores. Use bits per character throughout.

Use F82's 0.03 tolerance. If removing the copy costs at most 0.03 on incoming data,
release it. Otherwise keep both if either generator loses more than 0.03 without the
parent. Else replace the parent. Flag disagreement with the fixed-router decision.
The stricter 0.15 F94 threshold is a descriptive sensitivity check for parent value.
Keep all four decisions hypothetical on the same paths first. No tuning on open probes.

## Pass and stop

Compare keeping both to the first G return benefit above 0.03 for the selected parent
and compare dropping the copy to its incoming benefit at 512 (last 16). Show both
continuous scores and both controls, including task 83's access flag. These are
different objectives. Score the four old open probes and matched H at every clock and
512. For S use the two old S probes for learning diagnostics. Score missed forks
against the sharing baseline. One observation cannot establish a frequency.

Primary deployment clock is 128. Apply the temporary actions online from that checkpoint
on both triggers and both phases by continuing the surviving pair or all three. Require
each changed spelling's worst old cost ≤0.03 and new test loss within 0.03 of sharing at
512, plus no retained extra slot on plain H and the S control. Check costs before any
return practice. Report first-return performance separately. Failure on either changed
spelling rules out that policy at this clock. If no harmful case or no positive or
negative return example, the corresponding screening question is inconclusive.
Repeat the comparisons in GS if either primary scheduled fork protects either harmful
spelling within both margins or detects useful return value at any early clock.
Stop after that one matched reversal. No additional seeds. Abort for invalid data,
nonfinite losses, prefix or frozen-state drift, time/target misalignment or failed checks.
