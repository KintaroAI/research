# F00116 · Can two parts of the passage agree on when to commit?

**In progress · 28 December 2026** · [Plan](../tasks/00104-prefix-agreement.md) · [Reproduce](Makefile)

Require the original prefix and the eight-bit suffix lead to favor
the same predictor before dropping its rival. Test whether this removes
F114’s costly reversals while retaining useful savings. Measure loss and
work on earlier and new probes, then check actual CPU streaming with
both predictors’ prefix states cached.

The new 5,120 presentations and 80 timing rows are fixed. Synthetic
tests cover first and delayed agreement, prefix reuse, causal streaming
and costs. Frozen inference on CPU is next.
