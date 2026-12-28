# F00139 · Can a dormant reader help on the very first return?

**Planned · 28 December 2026** · [Plan](../tasks/00127-sparse-return.md) · [Reproduce](Makefile)

Test whether the two cheaper F138 rules preserve the first
unexpected Shakespeare prediction during continued learning.
Run 96 paired continuations from the twelve F135 pairs on
fresh passages, scoring before each update. Compare with
always mixing and measure actual cached prediction time.
