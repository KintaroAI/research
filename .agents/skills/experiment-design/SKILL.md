---
name: experiment-design
description: Turn a selected research hypothesis into a small controlled test, comparison or numbered task plan for a KintaroAI topic. Use before implementation or training.
---

# Design the smallest decisive comparison

Start with the decision this test should change. Read the relevant section of `REUSABLE_PREDICTORS.md`,
the closest report and the topic's `CLAUDE.md`. Identify the unresolved difference from prior work.

- Change one mechanism. Name the simplest plausible alternative explanation and the control that
  would expose it. Use matched starting weights, streams, evaluation opportunities and budgets where
  relevant. Account for extra predictions, inactive copies and optimizer state.
- Define what information each learner sees and when. Score before the update. Separate signals
  available online from evaluator-only labels, switch times and old examples. Use open probes for
  development and leave the closed exam sealed.
- Set the main metric, direction, checkpoints, decision margins and stopping rule before a run.
  Ground cutoffs in prior evidence. Include a condition for an inconclusive result. Start with the
  fewest informative arms and one or two seeds per arm unless the user specified another budget.

Before a full comparison add a [setup check](../../../LAB.md#before-spending-the-budget) to the plan.
Pass a known correct answer through the actual representation and readout, then demonstrate that
a relevant failure is detectable. Define eligible counts and limits for each critical group. Specify
which changes require a fresh check. A weak upstream component can hide success in the mechanism.

For temporary branching, include scheduled copies independent of surprise. Compare routed forecasts
with and without the parent on identical histories. A frozen parent's standalone score cannot show
that the router still uses it. Consult the plan for the full comparison.

For discussion, return the design in the response. For an authorized implementation, first record
the plan in the topic's `tasks/NNNNN-name.md`. Keep proposed extensions outside the current run.
