# 00046 · Is early or recurring random exploration more useful?

**27 December 2026** · [C55](../00055-random-exploration/README.md) · [C54](../00054-cell-curiosity/README.md)

C54's disagreement scores sometimes kept an entire pattern out
of practice. Test whether initial exposure is enough or whether
the cells benefit from occasional random choices throughout learning.

## Change only the timing of random inspection

Replay [C54's exact protocol](00045-cell-curiosity.md) on CPU with
one thread, seeds 42 and 43. Use the same initial weights, 64 fresh
batches of eight scenes, two groups of four SoftWTACells, local
label counts, private feedback and 4,096 frozen test scenes per
seed. Compute both groups' scores before either receives feedback.
Both groups always inspect one common scene. Keep the choice of
the first scene in an independently randomized batch as Random.
Shared maximizes mean disagreement with earliest ties. Use steps 1–64.

- Random uses the first scene on every step.
- Shared uses joint disagreement on every step.
- Warmup uses Random on 1–16 and Shared on 17–64.
- Periodic uses Random on 4, 8, …, 64 and Shared otherwise.

Both mixtures have 16 scheduled random choices and 48 guided
choices. Record how many random choices actually override the
current shared favorite. On the first step all candidates tie.
Require both controls to match C54's complete trajectories, states
and scores. Warmup must match Random through 16. Periodic must
match Shared through three. Match all 64 requests and 128 local
labels per run in cost. No replay or access to test feedback.

## Decision and diagnostics

Primary comparison at 64 is frozen joint 16-class Brier (lower is
better). Each mixture must strictly beat Shared on both seeds to
improve on disagreement and strictly beat Random on both to displace
random practice. Compare Warmup to Periodic by the same rule.
Reverse strict direction means harm. Mixed directions or any tie
are inconclusive. Use zero margin for this two-seed directional
pilot. Compare timing at 64 only, since earlier exposure budgets
differ. Show checkpoints 0, 8, 16, 32, 56, 64. Report joint
accuracy, both local scores and each side's minimum practice count
at 64 with frozen recognition on every tied minimum.

Track the same local patterns across arms as well. Preselect the
least practiced pattern for each side and seed under C54 Shared.
For the highlighted seed 42 right pattern 0 require both more
practice and fewer frozen errors than Shared to call it improved.
Report total test counts, absolute errors, worst-class accuracy
and any new missed classes so a change of identity cannot hide
a loss. Class labels for unchosen examples can be used only in
the retrospective audit. Inspect which portion of practice came
from random steps. Do not treat test scenes as independent seeds.

Stop on any control mismatch, state drift during evaluation,
unequal budgets, leakage or failed independent audit. Finish after
the two seeds without tuning. Keep the closed exam sealed.
