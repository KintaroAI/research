---
name: research-synthesis
description: Consolidate verified findings across KintaroAI reports, update the toolbox and research memory, or prepare a handoff after an experiment.
---

# Preserve what the evidence changes

At the end of every research iteration follow the [completion checklist](../../../AGENTS.md#complete-a-research-iteration)
before the completion commit and tag, including for negative and inconclusive results.

Start from the original experiment reports and any independent review. Separate evidence by task,
training budget, test conditions and seed. Track when several reports reuse the same checkpoints.
Keep planned work and in-progress readings distinct from completed results.

For a summary request, answer in the conversation. When maintaining the repository, update the
relevant records in place.

- Follow `CLAUDE.md` and the topic reporting guidance for technical reports, progress rows and
  current state. Preserve the experiment report as the source of exact measurements.
- In `TOOLBOX.md`, add the report reference and update the method that answers this problem.
  Include its strongest control and failure boundary. Use `research_tools/README.md` to maintain
  curated links and compatibility notes in `research_tools/methods.json` under the exact toolbox slug.
- Keep unresolved tests in `OPEN_QUESTIONS.md`. Record a decision in `DECISIONS.md` only when made,
  with the rationale, evidence and circumstances that would justify revisiting it.
- When the next step changes, update **Where to resume** in `REUSABLE_PREDICTORS.md`. Include the
  latest relevant result, any blocker and one concrete next action.

Run `./research check` from the repository root after catalog changes. Check the affected lookup
by method and report ID. Confirm that the linked evidence supports the actual wording.
