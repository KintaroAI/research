# c/00031 · Can repeated evidence tell us when to forgive a conflict?

**Planned · 2026-12-27** · [Plan](../tasks/00022-repeated-patches.md) · [Makefile](Makefile)

Allow a receiver to absorb its first conflict if it had already seen all
four input patches twice. This rule comes from earlier results. Use
the original stability and error limits before testing new seeds.

Run `make test run verify OUT=/tmp/column31` on CPU with a fresh output
directory and Python 3.10+.
