---
name: experiment-execution
description: Implement, run, monitor, reproduce or finalize an authorized KintaroAI experiment. Use for hands-on work on a specified comparison or run.
---

# Execute the agreed experiment

Use the root and topic `CLAUDE.md` files for current run, review and reporting rules. Check the user's
authorized scope and the numbered plan in the topic's `tasks/`. Record a missing plan before implementation.
Keep proposals for extra arms, seeds or changed criteria separate from the agreed comparison.

1. Identify the exact checkpoint, source revision, configuration, seeds and device. Inspect existing
   jobs and outputs before resuming or launching. Verify the topic environment and available hardware
   against the Makefile. Preserve existing results and unrelated processes.
2. Work in the topic's `dev/`. Record reproduction commands in the experiment Makefile and add the
   topic progress row when creating the experiment directory. Test the measurement on a known case
   and verify that only the intended state can learn. Run the [setup checks](../../../LAB.md#before-spending-the-budget)
   on the exact checkpoints and inputs. In a lab campaign record admission before the main comparison.
   Stop and document an upstream failure or missing required subgroup before spending the full budget.
3. Keep logs, videos and checkpoints under `~/data/research/<topic>/` and small temporary files on
   local disk. Track progress against planned checkpoints and stop conditions. Check exit status,
   expected artifacts and independent scoring before declaring completion.
4. Apply the topic review and write-up procedure. Before marking a result complete or tagging it,
   follow the [shared checklist](../../../AGENTS.md#complete-a-research-iteration) and
   [synthesis workflow](../research-synthesis/SKILL.md) for that iteration. For visual motor, arrange independent code and
   report readings and include the world-model video as applicable. The repository's standing
   commit, tag and push authorization covers finished experiments only. Verify the tagged model,
   evaluation and reproduction code against the run and check remote references after publishing.

For an interrupted run, record the output path, last verified checkpoint, remaining work and safe
resume action in the handoff. Distinguish an existing process from a completed result.
