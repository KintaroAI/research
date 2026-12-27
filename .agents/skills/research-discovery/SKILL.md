---
name: research-discovery
description: Find KintaroAI experiments, negative results, controls and reusable code when asked what was tried or where to start in this repository.
---

# Find the closest evidence

Run the relevant lookups from the repository root. Substitute the problem, tool or report ID.
See `research_tools/README.md` for search options. Use `--json` for structured results.

| Need | Example |
|---|---|
| Find a method by problem | `./research find "catastrophic forgetting"` |
| Check counterexamples | `./research find "local competition" --negative` |
| Inspect a technique | `./research tool temporary-branching` |
| Resolve a report ID | `./research experiment F94` |
| Trace related evidence | `./research related C31` |
| Locate implementations | `./research code "self-generated retention"` |

Use the index for leads. Read the numbered reports for the actual task, training budget,
baseline and strongest contrary result. Partial matches can be unrelated. Check them against the
original question and use `find --strict` to suppress them. Search alternative terms in `TOOLBOX.md` and topic notes if
a query misses. Check `DECISIONS.md` for reasons a promising direction was deferred.

When verifying a score, trace the reported metric to the function computing its numerator and denominator.
Identify the separate implementation for independent checks when available. A script entry point
alone cannot verify the measurement.

When reuse matters, follow the report's Makefile through imports into `dev/`. Check input shapes,
model count and saved state. For example, F94's sampler is reusable, but
`llm-fundamentals/dev/dream_check.py` checks for two predictors in `raw_losses`. A three-predictor
branch needs a compatible scorer. Verify the current source against the report's tag for reproduction.

Return the closest result and its limitation with report links, the reusable file and function if
requested, and the specific question still unanswered. Keep discovery read-only.
