# c/00121 · Can the visual selector learn through occasional wrong answers?

**In progress · 2026-12-29** · [Plan](../tasks/00112-selector-noise.md) · [Makefile](Makefile)

Compare [C120](../00120-selector-online/README.md)'s elimination
rule with restarting after contradictions and a distribution over
the same 24 possible keys. Test clean feedback and 5% symmetric
corruption on matched fresh images. Measure stable recovery,
untouched symbols and false changes separately. Check the
[visual path, observed labels and posterior](../tasks/00112-selector-noise.json)
before the main comparison.
