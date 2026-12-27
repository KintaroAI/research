# F00056 · Can the count tree shrink tenfold?

**Planned · 2026-12-27** · [Plan](../tasks/00043-prune-counts.md)

Discard rare contexts once, using only training counts and packed bytes to
choose the cutoff. Compare against keeping complete shorter depths at the
same budget. Test the tree alone and in [F00054](../00054-tree-after-learning/README.md)'s
frozen 75/25 mixtures. Measure the cost on rare endings.

Run `make test run verify page` with prior archives under `ROOT`.
