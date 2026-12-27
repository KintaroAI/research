# F00057 · Which branches change the forecast most per byte?

**Planned · 2026-12-27** · [Plan](../tasks/00044-branch-value.md) · [Reproduce](Makefile)

Spend the same packed count budget as [F00056](../00056-prune-counts/README.md).
Rank each ending by how much its training distribution differs from the
shorter prediction, weighted by training count and divided by storage cost.
