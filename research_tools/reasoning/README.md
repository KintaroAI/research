# Can agents improve an experiment before seeing the result?

**27 December 2026 · Retrospective pilot.** Keep the current design guidance. Agents contributed useful
controls, but the proposed revision showed no consistent improvement. The numerical forecasts were
poor even when the agent correctly anticipated a failure mode.

[Protocol](PLAN.md) · [Scores and paired differences](SCORES.md) · [Cases and evidence](cases.json) · [Reproduce](REPRODUCE.md)

## What changed

Six fresh sessions each saw 12 short cases without results. Each condition ran twice, in opposite case
orders. All received the same background, endpoint, threshold and word budget. The only intentional change
was the design advice in [the prompts](packets.py).

- **Plain** requested an estimate, probability, uncertainty and proposed experiment.
- **Current** added the general guidance from [experiment-design](../../.agents/skills/experiment-design/SKILL.md)
  on controls, information access, resource matching and decision criteria.
- **Candidate** also asked for a reference forecast, a way to falsify the preferred explanation and
  a way to fund that check within the existing budget.

We selected four language, four visual-motor, two local-cell and two sorting experiments with countable
outcomes. Six outcomes met their threshold and six did not. Thresholds came from plans, prior comparisons
or evaluation yardsticks, as specified per case. Agents saw the thresholds. The target was the
**observed result of the historical procedure**, even when an agent proposed a change. Historical plans
had no consistent numerical forecasts to compare. We used them only for design review.

## Results

| Condition | Mean absolute forecast error in percentage points ↓ | Brier score ↓ | Design with short historical summaries /10 ↑ | Design with full historical plans /10 ↑ |
|---|---:|---:|---:|---:|
| Historical design | — | — | 7.62 | 9.67 |
| Plain | 24.46 | 0.276 | 9.50 | 8.85 |
| Current | 26.28 | 0.324 | 9.56 | 8.96 |
| Candidate | 24.64 | 0.317 | 9.48 | 9.06 |

**Accuracy.** Simply predicting the supplied threshold averaged 24.38 points of error. Giving every
event a 50% chance scored 0.250 on the Brier measure. None of the three conditions beat either
reference on average. The candidate reduced the current guidance's error by 1.64 points. The paired
95% bootstrap interval for candidate minus current ran from −5.28 to +1.99. The direction remains uncertain.

**Design.** Two independent ratings were collected for each of 84 plans, including the 12 historical
summaries. Reviewers saw randomized labels and no forecasts, outcomes or arm identities. They assessed
causal isolation, measurement, alternative explanations, feasibility and decision criteria. The candidate
scored 0.08 below current on average and won 5, tied 4 and lost 3 cases. Current exceeded plain by just
0.06 points with a paired interval from −0.35 to +0.50.

**The rubric hit its ceiling.** Current received 10/10 on 31 of 48 individual ratings. Its mean left
only 0.4375 points available, making the planned 0.5 improvement impossible. We kept the threshold
and report this as a flaw in the evaluation. The other two design criteria also failed. The candidate
won fewer than eight cases and neither complete panel preferred it. For workload, each panel used two
reviewers handling disjoint halves of the 12 cases. We interpreted the two-reviewer rule as two panel
means, one full set of scores each. Within each panel one half favored the candidate. The criterion also
fails if unanimity across all four reviewers is required.

**Six late edits.** The second candidate author revised six plans seconds after the review packets
were prepared. Both rounds rated the same earlier versions. Forecasts were unchanged. Even giving
every [edited plan](late_edits.json) perfect scores while holding other ratings fixed would raise
the candidate to 9.67 and just six case wins. That could reverse the small mean difference but
would still fall short of the adoption criteria.

**The historical comparison reversed under a sensitivity check.** In the initial review current beat
the short historical summaries on 9 of 12 cases. We then asked four fresh reviewers to repeat the
comparison in two panels using the full archived plans. The 72 agent proposals stayed unchanged.
Current now won only 3 cases. Its average was 0.71 below the full plans, with a paired interval
from −1.29 to −0.10. Summaries can omit safeguards. Conversely, length, detail and recognizable style
can favor a full plan. Reviewers also changed. We cannot attribute the reversal to any single cause or
claim that the agents improved on the historical plans.

## What the averages hide

- **Branch assignment, [F58](../../llm-fundamentals/00058-fast-opening/README.md).** Every forecast
  put the saved branch above 82% of returning story updates. It received 19/1,024, or 1.86%. The saved
  branch learned Shakespeare while the live branch kept stories. Both current-guidance proposals
  suggested running two learning rates with the same split time, a useful way to separate timing from
  rate. They omitted the [original plan's](../../llm-fundamentals/tasks/00045-fast-opening.md)
  reverse-order requirement. That order actually failed to trigger. Keep both checks when budget permits.
- **Planning, [V475](../../visual-motor-agent/00475-dream-planner/README.md).** Every agent mentioned
  blocked or repeated actions. Forecasts still ranged from 73.61% to 88.2% solved. The planner solved
  83/288, or 28.82%. All 205 timeouts revisited a state. Naming a failure does not quantify its effect.
- **Exploration, [V466](../../visual-motor-agent/00466-random-directions/README.md).** The new proposals
  included masking the same command targets in the greedy control. This could isolate the effect of
  exploring from the effect of fewer labels. A matched greedy continuation costs extra. Preserve the
  [original checks](../../visual-motor-agent/tasks/00481-random-directions.md) on navigation and actual
  collision exposure. The new control has not been executed.

## Scope and next test

The case preparers saw the reports. Authors and reviewers worked in fresh sessions on a shared machine,
with the same model family. This is a small deliberately selected sample with related experiments.
The paired intervals account for repeated attempts per case but cannot remove common model bias or
prompt effects. Four historical task files first appeared in the same commits as their reports.
The full-plan review was added after the first ratings and kept separate from the adoption rule.
No proposed changes were trained or evaluated on the closed exam.

Use agents to **critique an existing plan**. On fresh cases, give both arms the full plan. Compare the
unchanged plan with one targeted amendment under a matched budget. Use direct pairwise preferences with
ties and ask which safeguards were gained or lost. For the strongest amendment, run the control and see
whether it changes the scientific decision. Keep forecasting accuracy separate from that decision.
