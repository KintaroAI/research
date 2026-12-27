# F00024 · Which old parts can still work with the new model?

**Planned · 2026-12-27** · [Plan](../tasks/00011-module-cross.md) · [Makefile](Makefile)

Cross the token and position embeddings, the middle feedforward bank and the rest
of each [F00022](../00022-tiny-experts/README.md) model before and after the switch.
Can any combination recover Shakespeare while keeping the new story skill? Check
the original expert choices separately on a fixed subset. Frozen CPU evaluation only.
