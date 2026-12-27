# F00054 · A tree after continued learning

**Planned · 2026-12-27** · [Plan](../tasks/00041-tree-after-learning.md)

Test whether F00053's final Winner pair still earns its extra storage and
prediction cost when a single Transformer can consult the same frozen
F00049 tree. Use F00052's fixed 75/25 mixture on all four open probes
and both learning orders. Recheck the original byte scores before comparing
predictions on the shared 27-character alphabet.

Run `make test run verify page` with the earlier archives under `ROOT`.
