# c/00087 · Should a cell skip a lesson when only one reader changes?

**In progress · 2026-12-28** · [Plan](../tasks/00078-agreeing-readers.md) · [Reproduce](Makefile)

[C85](../00085-transition-votes/README.md) treated one reader
changing as a vote for no lower change. Test whether withholding
that vote lets more lower cells learn the correct table.
Compare all reports, agreement and matched random withholding.
Measure live errors, readiness and transfer on four repeated
and two fresh layouts, with one, two and four flips per step.
