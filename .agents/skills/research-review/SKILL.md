---
name: research-review
description: Independently audit a KintaroAI experiment plan, implementation, result or report for confounds, leakage, measurement errors and unsupported claims.
---

# Review the claim independently

Recover the intended comparison from the numbered task plan before judging the conclusion. Check
the topic's `CLAUDE.md` for review requirements. Trace the data and scoring from the experiment
Makefile through the relevant source. Work from existing outputs for a result audit. Preserve the
artifacts under review and state which findings could be independently recomputed. If you authored
the work, label your own check as a self-review. For an independent reading, give a fresh reviewer
the question, plan and relevant artifacts without coaching them toward an expected result.

Check [upstream prerequisites](../../../LAB.md#before-spending-the-budget) against the actual configuration.
Look for changed input formats, insufficient coverage or a scorer that accepts corrupted inputs.
Pick the strongest competing explanation. Use the checks that could change this verdict.

| Claim | Check |
|---|---|
| Retention | Was the skill acquired first? Compare the routed answer and each predictor before return practice. |
| Early warning | Count misses, false alarms and delay on every stream. Look for source cues from state resets or future labels. |
| Better routing | Separate correct predictions from fallback and refusal. Match coverage and charge for challenger evaluations. |
| Generalization | Check whether histories, layouts, prompts or checkpoints overlap. Repeated draws on one trajectory share evidence. |
| Composition | Determine who supplied the route. Check frozen constituents and unseen operation orders. |

For a headline number, recover its numerator, denominator, units and comparator or trace the loss
calculation. Check per-source costs and failed seeds behind an aggregate. Keep the closed exam sealed.

Lead with findings ordered by impact and link the exact file, measurement or report section.
Distinguish a failed test from an unmeasured claim. State what survives the audit, what remains
uncertain and the cheapest check that could resolve it. Disclose any limits on independence.
