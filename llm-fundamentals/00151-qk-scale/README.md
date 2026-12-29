# F151 · Can bounding attention scores prevent high-rate failure?

**Planned · 29 December 2026** · [Plan](../tasks/00139-qk-scale.md) · [Admission rules](../tasks/00139-qk-scale.json) · [Makefile](Makefile)

Test per-head RMS normalization of queries and keys on [F143](../00143-crossed/README.md)
Dense and Cross. Use the [F148](../00148-rate-check/README.md)
20,000-update stream and 0.0015 peak rate. Recheck the archived
plain Dense control. Score held loss, saturation and update cost.
Test stability separately from preservation of quality.
