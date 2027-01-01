# Research continuity

At the start of every session, read [REUSABLE_PREDICTORS.md](REUSABLE_PREDICTORS.md).
Start with [Where to resume](REUSABLE_PREDICTORS.md#where-to-resume) and check the latest linked evidence before continuing the research.

Keep **Where to resume** current. Update it in the same change whenever a result, decision, blocker
or change in priorities affects what comes next. Before ending a research session, verify that it
briefly states the current status, the latest relevant finding with a link to its report when available,
and the next concrete step. For unfinished work, include enough detail to resume without repeating it.

## Research workflow

When beginning a research question, run `./research brief` once from the root. It loads the current
tool names with one practical lesson per category. With little context left use `./research brief --short`
or read [the short guide](research_tools/BRIEF.md). Combine a signal, a decision and a control.
Check the relevant original reports before relying on a finding. Label untested combinations as proposals.

From the repository root, try `./research find "catastrophic forgetting"`, `./research related C31`
or `./research code "self-generated retention"`. The [command guide](research_tools/README.md) explains
coverage and examples. Read [open questions](OPEN_QUESTIONS.md) for unresolved tests and the
[decision history](DECISIONS.md) before reopening a deferred direction.

Use the relevant repository skill for the task. If a skill isn't listed in the session, follow its linked
instructions directly. The skills describe workflows and grant no additional permissions.

| Task | Skill |
|---|---|
| Evaluate associative recall, revised facts or evidence for a reader | [memory-evaluation](.agents/skills/memory-evaluation/SKILL.md) |
| Locate evidence, counterexamples or code | [research-discovery](.agents/skills/research-discovery/SKILL.md) |
| Combine techniques and rank hypotheses | [research-exploration](.agents/skills/research-exploration/SKILL.md) |
| Specify a small test and its controls | [experiment-design](.agents/skills/experiment-design/SKILL.md) |
| Implement or run an authorized comparison | [experiment-execution](.agents/skills/experiment-execution/SKILL.md) |
| Check a claim, experimental design or implementation | [research-review](.agents/skills/research-review/SKILL.md) |
| Consolidate findings and update research memory | [research-synthesis](.agents/skills/research-synthesis/SKILL.md) |

For associative memory use [the suite](MEMORY_EVAL.md). Start with `./memory-eval check` and
`./memory-eval run --system notebook --system recent`. Give subagents the same input digest,
k and reader, with separate output directories. Report all required sources at k separately
from answer accuracy. Keep the closed exam sealed.

## Research lab and setup checks

For autonomous work use the [lab](LAB.md) and `./lab queue`. A proposal grants no permission.
Keep the scope, success condition, time and experiment budgets explicit. Check `./lab status NAME`
before resuming a campaign. Record blocked and inconclusive attempts too.

Before a costly comparison, follow [Before spending the budget](LAB.md#before-spending-the-budget).
Name the upstream failure that could invalidate the conclusion and test for it on the actual task.
Verify a known-good path, a shortcut or damaged control, scoring, eligible cases and critical subgroups.
For a visual task first round-trip the true frames through the exact encoder, decoder and readout.
Check objects, actions and temporal alignments separately. See [the cursor failure](LAB.md#the-cursor-example).
Stop downstream work if a prerequisite fails. Requalify when the setup changes. Include the evidence,
thresholds and remaining limits in the report. Update the [queue](research_lab/queue.json) with
changed priorities and run `./lab check` alongside the research catalog checks.

## Complete a research iteration

Before marking **each** iteration complete or tagging it, follow the
[research-synthesis skill](.agents/skills/research-synthesis/SKILL.md). Include negative,
inconclusive, stopped and replication results. Apply these steps per report even in a parallel batch.
Keep active work clearly provisional. Include the updates in the same change as the finished result.

1. Link the report from the relevant method in [TOOLBOX.md](TOOLBOX.md), add its reference definition
   and update coverage. Replace provisional text with the verified result, its strongest control
   and its limit. For unnumbered investigations link the evidence where it changes the guidance.
2. Review the affected [curated methods](research_tools/methods.json). Update reusable code,
   compatibility, evidence, caveats, relationships and next tests where applicable. Check the
   [compact lessons](research_tools/BRIEF.md) for changed advice or a new category. Keep one short
   lesson per category. The [index guide](research_tools/README.md#maintaining-the-index) covers the formats.
3. Update [open questions](OPEN_QUESTIONS.md), [decisions](DECISIONS.md) and
   [Where to resume](REUSABLE_PREDICTORS.md#where-to-resume) as the findings warrant.
4. From the root run `./research check` and `python3 -m unittest discover -s research_tools`.
   Inspect `./research experiment ID`, `./research tool "method"`, `./research code ID` and
   `./research brief --short` with the actual report ID and method. For unnumbered work use the
   relevant method or search instead. Compare the returned advice and every mention of the new ID
   in the guides to the report. Check for stale pending claims even when validation passes.
   Resolve issues affecting the iteration before the final commit and tag.

## Find context as needed

Use the [toolbox index](TOOLBOX.md#find-a-tool) to find methods, controls, negative results and original
reports by problem. For branching, start with [copying a learner](TOOLBOX.md#copying-a-learner-under-conflict)
and [self-generated retention tests](TOOLBOX.md#self-generated-retention-tests).

| Question | Where to look |
|---|---|
| What is active and how do we work here? | [Repository overview](README.md#topics) · [Workflow, data locations and conventions](CLAUDE.md) |
| How can a long context retain precise details? | [Long-context methods and searchable memory](LONG_CONTEXT.md) · [Attention replay without model weights](ATTENTION_REPLAY.md) |
| How could predictors branch, protect skills and reuse layers? | [Branching and local prediction](BRANCHING.md) · [Weight protection and shared layers](TRANSFORMER_PLANE.md) |
| How could cells organize and route signals? | [Cortical competition](CORTICAL_COLUMNS.md) · [Thalamus and sorting](THALAMUS.md) · [Local learning and reward](LOCAL_LEARNING.md) |
| How could predictors teach or inform each other? | [Communication](COMMUNICATION.md) · [Masked prediction and slower teachers](MASKED_PREDICTION.md) |
| Which biological ideas inspired the hypotheses? | [Brain map](BRAIN.md) · [Perception, imagery and inner speech](IMAGERY.md) |
| How did the plans evolve? | [Original routed prediction plan](RESEARCH_PLAN.md) · [Early visual-motor plan](visual_motor_learning_plan.md) · [Initial Transformer design](visual_motor_learning_transformer.md) |

For a specific experiment, use the topic's progress table to locate its report. Check the report for
exact results and limitations. Consult the topic guidance for setup and reproduction.

| Topic | Experiments | Guidance |
|---|---|---|
| LLM fundamentals | [Progress](llm-fundamentals/README.md#progress) | [Setup](llm-fundamentals/CLAUDE.md) · [Experiment protocol](llm-fundamentals/dev/EXPERIMENT_PROTOCOL.md) |
| Columns | [Experiments](column/README.md#experiments) | [Setup](column/CLAUDE.md) · [Experiment protocol](column/EXPERIMENT_PROTOCOL.md) |
| Sorting | [Current state and experiments](thalamus-sorter/README.md) | [Setup](thalamus-sorter/CLAUDE.md) |
| Visual motor | [Progress](visual-motor-agent/README.md#progress) | [Setup](visual-motor-agent/CLAUDE.md) · [Architecture](visual-motor-agent/ARCHITECTURE.md) · [Notes by topic](visual-motor-agent/CLAUDE.md#the-notes) |
