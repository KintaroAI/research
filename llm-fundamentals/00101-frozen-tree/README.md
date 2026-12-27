# F00101 · Can a frozen specialist raise two more precise predictors?

**In progress · 27 December 2026** · [Plan](../tasks/00089-frozen-tree.md) · [Reproduce](Makefile)

Compare two continued learners, four flat competitors and two frozen parents with
four children. Check whether small opposing shifts improve on exact copies and
whether the selected child earns its place on unseen continuations. The planned
decision uses both original [F64](../00064-local-split/README.md) orders.

The initial trees and flat controls finished. All shifted children received updates
in each order. Pair and Twins are in progress. The loss comparison still needs
both controls and an independent replay.
