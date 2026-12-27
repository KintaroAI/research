# 00083 · Can a useful parent be hard to reach?

**Prospective measurement plan · 27 December 2026.** This is a design and scoring check for
[temporary branching](../../REUSABLE_PREDICTORS.md#1-temporary-branching) before training.
It applies the single-editor approach from the [workflow pilot](../../research_tools/critique/README.md)
and a separate check on the scoring implementation. No training or new inference in this step.

## Decision and one added measurement

Keep the comparison of sharing, a permanent copy at the alarm and temporary copies at an alarm
or on a fixed schedule. Preserve equal trial allowances, matched inputs, the frozen parent, the
copied optimizer and the original acquisition and retention measures. Keep real probes and return
identities out of the branch decision. Score the first **128 real targets** of an old skill on
the same predictions, before any update on the return.

A fresh editor proposed measuring the difference between ability and access. For parent P, its
copy C and the other learner, use the mean loss in bits per character over exactly those targets.

- A = loss without P minus P's own loss. A positive value favors the parent alone.
- B = loss without P minus loss with all three. A positive value favors keeping P available.
- A − B is the loss of the deployed mixture relative to P alone.

On **A > 0.03, B ≤ 0.03 and A − B > 0.03**, investigate access to the skill before classifying
the parent as redundant. A parent may be useful yet receive too little initial probability.
Use 0.03 as a diagnostic margin from [F94](../00094-dream-check/README.md). It is uncalibrated on
single excerpts. This flag cannot override an online decision or the original success criteria.
If B exceeds the margin, the parent already improves the route by that criterion. When A is
small this particular check says little about access. Report continuous A and B in every case.

## Are there enough observations?

At 16, 32, 64 and 128 completed updates **since forking**, record the proposed action without
executing it in the initial study with common trajectories. Link each decision to the first
subsequent eligible real return. Do not create new returns or practice on previously seen text.
A late return linked to all four clocks is one outcome. It tests the forecast of later usefulness.
It cannot show what would have happened had practice resumed earlier. If the first return precedes
a decision, exclude it for that decision. Report missing forks, returns and forecasts separately.
For the later online study a released branch is unobserved unless its matched forecasts already exist.

Per clock, trigger policy and skill, report flagged / eligible (A > 0.03) / all matched returns,
distinct trajectories and the number with enough initial probability headroom. A zero eligible count
is inconclusive. One eligible return can demonstrate a failure mode but cannot estimate its frequency.
Reused starts, orders and generated draws are dependent. Report them separately.

The [three-model router](../dev/third_branch.py) assigns switch probability h = 1/256 per target.
The mixture includes the path that starts on P with probability w and never leaves it. For N targets,

    A − B ≤ (−log2(w) − (N−1) log2(1−h)) / N.

Thus the gap can exceed 0.03 at N = 128 only for **w < 0.114794** (rounded). Resetting to thirds caps
it at 0.017985. Carry the actual pre-return probabilities across all source changes. In
[F89](../00089-parent-returns/README.md) the three returning story parents started near 0.00602,
0.01055 and 0.00198 after 512 excerpts. This shows feasibility there. Frequency at the four
earlier clocks is unknown. Keep the generated test distinct. It starts with equal family priors
per generator, carries history across rows and measures the value of the parent on generated text.

## Records and controls

Log trajectory and starting state IDs, schedule and phase, trigger and fork times, elapsed updates,
learner IDs and roles, model and optimizer hashes, update recipients and costs. Before the return
update, log ordered excerpt and target indices, pre-target probabilities and per-target losses for
P, C, the other learner and all three routes (all, without P, without C). Save the generated
draw, generator, row and position keys separately. Join on the same targets and history.
Keep source, role probes and return boundaries evaluator-only. Never train on the logs or
generated passages. Check parent and optimizer hashes stay fixed. The existing
[training step](../dev/third_branch.py) can still update the parent and needs a freeze guard.

For actual removal at the evaluation point, merge the removed prior into the surviving sibling,
retain the other prior, and use the two-way switch probability. Also keep the three-way router
and replace just the missing slot's probabilities with its sibling's on each target. Begin from
the same carried priors. This sensitivity check needs no extra network calls. Report discrepancies
in the decision with the two-way comparison. A difference that disappears with fixed routing
may come from the transition rule. Preserve the historical algorithms and scores.

Before an implementation run, verify both paths against a direct calculation on archived F94
losses. Duplicate either predictor and require agreement to 1e−12 bits per target with
fixed routing. Stop on failed shape, ordering, unit, probability, alignment or parity checks.
No closed exam access. The full training protocol and admission criteria remain to be specified.

## CPU check on archived losses

**27 December 2026 · Passed.** [Scorer](../dev/return_access.py) · [Checks](../dev/test_return_access.py)

Used the hash-checked open F94 draw 2915 from starting pair 64-SG, with 8,192 ordered targets
per generator. F94 stores natural-log losses as generator × row × predictor × target. For each
generator, move predictors to the last axis before flattening the ordered targets. Convert to
float64 bits once for the three-way filter. Check both filters against a direct probability
calculation. Copy each old learner's losses exactly and split its starting probability in half.

| Generator | Duplicated learner | Two minus three, bits per character |
|---|---|---:|
| 0 | 0 | +0.002626714 |
| 0 | 1 | −0.000221309 |
| 1 | 0 | −0.000147362 |
| 1 | 1 | +0.002675185 |

All four first predictions agreed. All four second predictions differed. With three learners,
a member of the duplicated pair switches to the unrelated learner with probability h/2.
In the original two-way router that probability is h. This changes the total probability
assigned to the duplicated pair. The shift is small on these averages but can masquerade
as value from a copy. Keeping the router fixed and replacing either sibling with the other
gave exactly zero difference on every target as required. The two-way route after merging
the priors reproduced the original pair within 1e−12 bits per target.

A constructed 128-target return confirms the access test is reachable. With initial parent
weight 0.01, give the first actual target 32 times more probability under the parent than under
either alternative. Give all three identical losses on the remaining targets. A = 5/128 and
B = log2(1.31)/128. Both controls flag limited access. Uniform starting weights prevent the flag.
These are scoring checks. No early returns or trained temporary branches were evaluated.

From the repository root, with the topic environment and the open F94 loss archive available, run

```sh
cd llm-fundamentals/dev
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  venv/bin/python -B -m unittest -v test_return_access test_third_branch test_dream_check
```

All 14 checks passed. A skip of the archive test means only the synthetic checks ran.
