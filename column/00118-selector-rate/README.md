# c/00118 · Will a tenfold smaller selector step preserve the addresses?

**In progress · 2026-12-29** · [Plan](../tasks/00109-selector-rate.md) · [Makefile](Makefile)

[C117](../00117-release-selector/README.md) lost addresses briefly
on all four delayed runs. Repeat the same four starts. After 48
upper-only steps compare selector rates of 0.005 and 0.0005 with
the upper rate fixed. Require active weight changes, continuous
routing and all final task gates. Repeat the [setup checks](../tasks/00109-selector-rate.json)
before admission. The mapping stays fixed.
