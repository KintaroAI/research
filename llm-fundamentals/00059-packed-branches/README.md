# F00059 · How much can the same ranking buy with fewer bytes?

**Planned · 2026-12-27** · [Plan](../tasks/00046-packed-branches.md) · [Reproduce](Makefile)

Keep [F00057](../00057-branch-value/README.md)'s exact training-only
order. Pack all counts more compactly and extend that prefix up to
3,883,640 bytes. Check the frozen predictions against the original prefix
and the full tree on the same four open tests.
