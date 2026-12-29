# F148 · Did graph replay cause the Dense failure?

**Planned · 29 December 2026** · [Plan](../tasks/00136-rate-check.md) · [Setup checks](../tasks/00136-rate-check.json) · [Makefile](Makefile)

Dense-1461 lost over three bits/byte during [F146](../00146-story-depth/README.md)
on the 4090. Test whether this recurs on the 3090 with both eager
updates and replay. Pair each mode with the original rate and a
fivefold reduction using the same starting weights and 20,000 updates
of the same byte stream. Check a low-rate fit and score controls before
admitting the comparison. One start can nominate a setting for a
longer test. It cannot establish stability on other devices or seeds.
