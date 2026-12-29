# F159 · Does pooling alone save enough time?

**Planned · 29 December 2026** · [Plan](../tasks/00147-normalized-cost.md) · [Admission checks](../tasks/00147-normalized-cost.json) · [Makefile](Makefile)

[F144](../00144-graph/README.md) changed history and channel mixing
together. Test whether keeping full channel mixing and pooling older
history (Tree) still gives a useful speedup after [F156](../00156-story-normalized/README.md)
normalization. A win requires at least **1.25×** Dense throughput
at 2 × 8,192 targets in each of four paired rounds.

Compare Dense, Tree, Exact and Cross on the same RTX 4090. Check the
actual normalized graph against eager updates before timing. Hold the
budget at 16,384 targets for contexts of 2,048, 8,192 and 16,384.
Include one 32,768-byte stream separately. These disposable synthetic
training steps measure cost. Story quality and inference need separate
tests.
