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
| Locate evidence, counterexamples or code | [research-discovery](.agents/skills/research-discovery/SKILL.md) |
| Combine techniques and rank hypotheses | [research-exploration](.agents/skills/research-exploration/SKILL.md) |
| Specify a small test and its controls | [experiment-design](.agents/skills/experiment-design/SKILL.md) |
| Implement or run an authorized comparison | [experiment-execution](.agents/skills/experiment-execution/SKILL.md) |
| Check a claim, experimental design or implementation | [research-review](.agents/skills/research-review/SKILL.md) |
| Consolidate findings and update research memory | [research-synthesis](.agents/skills/research-synthesis/SKILL.md) |

## Find context as needed

Use the [toolbox index](TOOLBOX.md#find-a-tool) to find methods, controls, negative results and original
reports by problem. For branching, start with [copying a learner](TOOLBOX.md#copying-a-learner-under-conflict)
and [self-generated retention tests](TOOLBOX.md#self-generated-retention-tests).

| Question | Where to look |
|---|---|
| What is active and how do we work here? | [Repository overview](README.md#topics) · [Workflow, data locations and conventions](CLAUDE.md) |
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
