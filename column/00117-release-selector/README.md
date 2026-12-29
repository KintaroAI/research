# c/00117 · Can the visual selector resume learning after 48 updates?

**In progress · 2026-12-29** · [Plan](../tasks/00108-release-selector.md) · [Makefile](Makefile)

[C116](../00116-recursive-reuse/README.md) observed one collapse when
a fitted selector continued to update alongside a new reader. Test
whether a fixed delay of 48 updates preserves its choices on that
start. Compare immediate, delayed and frozen selectors, then repeat
with fresh upper weights and streams. Keep the same visual mapping.
Check the [prerequisites](../tasks/00108-release-selector.json)
before the main comparison.
