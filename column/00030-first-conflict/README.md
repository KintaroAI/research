# c/00030 · Can one early contradiction be absorbed safely?

**Planned · 2026-12-27** · [Plan](../tasks/00021-first-conflict.md) · [Makefile](Makefile)

Start every receiver with enough reserve to absorb one contradiction.
Keep the mature rule, sparse access, votes and retirement criteria
unchanged. Test the original error limits and 32-update deadline before
opening any held-out conditions.

Run `make test run verify OUT=/tmp/column30` with a fresh output directory,
Python 3.10+ and a CPU.
