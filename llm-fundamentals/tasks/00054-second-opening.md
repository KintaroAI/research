# 00054 · Does the local split work on a different start?

**2026-12-27** · [F00067](../00067-second-opening/README.md)

F00064's first complete trajectories passed in both directions. Require
identical results on its verification run for comparison. Confirm on
a second initialization and first-pass permutations using seed 2841.
Among F00063's shuffled trials this gave the longest observed delay,
27 novel excerpts. That makes it a deliberate stress test of retention.
Only the detector has seen that permutation. Transformer performance on
it is unknown.

## Repeat exactly

Run [F00064](../00064-local-split/README.md)'s original training code with
the new seed and the matching F00063 trial. Use the same architecture,
optimizer, 0.001 opening rate, 0.0001 rate after recruitment and the
same average, alarm, switches, mixture and single-update policy. Preserve
the original one-pass, no-replay protocol with 6,144 rows per source.
Use all 32 return visits in F00040's fixed order and identical four open
tests. Compare the new scores against the same-seed single model and
paired Fixed controls, separately for both directions.

Apply the complete [F00064 protocol](00051-local-split.md) including all
early stops. Require a first alarm within 32 new excerpts, at most 0.03
familiar damage versus pre-switch Live, at most 0.03 new cost versus
Fixed’s pair at both endpoints, at least 0.10 acquired on both new tests
at the end of the absence and 0.03 saved over Fixed Live during returns.
Record the separate 0.03 test against Fixed’s pair and any change of roles.

Check that the original seed, input data, permutations, alarm history,
starting weights and implementation agree with their respective archives,
including distinct starts and identical returns across seeds. Verify
by rebuilding the complete training on the same GPU. No rate search,
extra passes or changes to training in response to the results.
