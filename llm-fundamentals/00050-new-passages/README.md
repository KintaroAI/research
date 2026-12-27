# F00050 · Does the suffix tree win on other passages?

**Planned · 2026-12-27** · [Plan](../tasks/00037-new-passages.md)

Test whether [F00049](../00049-cautious-branches/README.md)'s cautious
suffix tree keeps its advantage over two neural memory systems on F00040's
other open passages. Use the original tree as a control and the frozen
joint Transformer as a reference. Keep a shorter confirmation separate.
All models score the same targets without learning.

Run `make test run verify page` with the earlier archives under `ROOT`.
