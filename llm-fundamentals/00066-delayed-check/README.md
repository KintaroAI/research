# F00066 · Does a temporary winner still predict well after a gap?

**Planned · 2026-12-27** · [Plan](../tasks/00053-delayed-check.md) · [Makefile](Makefile)

Keep [F00063](../00063-longer-comparison/README.md)'s 32-row comparisons.
For every qualifying copy, freeze both predictors, skip 32 rows, then ask
whether the same copy earns more than 64 bits over the following 32 rows.
Start with the ordered documents that triggered the early alarms.
