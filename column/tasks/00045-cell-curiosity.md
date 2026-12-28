# 00045 · Can disagreement guide practice in a network of learning cells?

**27 December 2026** · [C54](../00054-cell-curiosity/README.md) · [C53](../00053-shared-questions/README.md) · [C16](../00016-receptive-fields/README.md)

Move from C53's predefined explanations to trainable local cells.
The first question is whether choosing what to inspect by disagreement
improves the network's predictions over random inspection. The second
is whether neighboring groups benefit from sharing those decisions.

## One network and a common stream

Use C16's make_conjunction_data with two eight-dimensional fields,
four patterns per field and noise 0.2. Use its feature values directly
for the two local targets. Define the joint class as 4 times left plus
right. Each of seeds 42 and 43 generates 512 practice scenes (64 fresh
batches of eight), then 4096 new test scenes with the same pattern
centers. Discard unchosen candidates each step. Keep tests separate.

Two neighboring groups each see only one field. Each group has
four independently initialized SoftWTACell(8,8) cells. Use CPU,
one thread, torch seed equal to the data seed, left group first.
Use instantaneous competition, C16 temperature 0.3, learning rate
0.2 to adapt within 64 updates, match threshold 0.5 and usage decay
0.99. No warmup. Each prototype has four local label counts starting
at one each. The nearest prototype's normalized counts predict
the field's pattern. A cell updates only on its group's chosen
example. Apply the existing Hebbian/recruitment update and add one
observation to the updated prototype's counts. Keep previous counts
when a prototype moves. No other labels, shared weights or replay.

The group averages four predictive distributions. Curiosity for a
candidate is the sum over classes of the population variance of
the four forecasts. The coordinator can see only the two score
vectors. Commit both choices before feedback. Break ties by the
earliest candidate. Run a single matched comparison from identical
initial states, computing both score vectors in every policy.

- Random takes the first item of each random batch for both groups.
- Independent maximizes each group's own score separately.
- Shared maximizes the mean of both groups' scores for both.
- Late uses Shared for 56 then Independent for eight.
- Spaced uses Independent every eighth step and Shared otherwise.

Each group gets one private pattern label per step. Log scores,
choices, counterfactual local choices, predictions before updates,
actual winners and feedback. Save model states at 0, 8, 16, 32, 56
and 64. On each frozen test, multiply the two group distributions
to forecast the 16 combinations. Score all test scenes, including
examples on which both groups are confident. No test feedback.

## Decision and limits

Primary score is mean sum of squared errors across the 16 classes
(multiclass Brier, lower is better). Report exact pair accuracy,
local Brier and accuracy, used prototypes, distinct requests and
how often the joint decision overrides a group's own choice. Report
per seed. A uniform forecast must start at 15/16 Brier. Compare
Independent and Shared separately to Random at 32 and 64. Require
strictly lower Brier on both seeds at both checkpoints to call a
consistent gain. Four losses indicate consistent harm. Otherwise
call it mixed. Use zero as a directional pilot threshold. C53's
binary tolerance does not transfer to the new task.

Secondary comparisons at 64 are Shared versus Independent, Late
and Spaced versus Shared, and Spaced versus Late. Require the same
strict direction on both seeds and report tradeoffs in distinct
requests. Keep these comparisons descriptive. Show the outcome for
each group even if the network as a whole improves. A forced split
of fields does not establish spontaneous specialization, persistent
memory or skill reuse. The two seeds are a screen, not confirmation.

Stop on leakage, state drift during testing, mismatch between
common prefixes, unequal budgets, failed independent verification
or after the two seeds. No tuning or closed exam.
