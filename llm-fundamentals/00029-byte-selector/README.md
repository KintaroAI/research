# F00029 · Can a byte table replace the second forecast?

**Running · 2026-12-27** · [Plan](../tasks/00016-byte-selector.md) · [Makefile](Makefile)

Try routing between F00025's two frozen snapshots with a pair of training-only byte
tables. If the text layout makes the sources easy to distinguish, a cheap selector
may preserve quality with one requested Transformer forecast per byte. Measure the
extra context work at switches and test letter identity and layout separately.
