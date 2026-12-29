# F160 · Do summaries need the right text?

**Planned · 29 December 2026** · [Plan](../tasks/00148-summary-content.md) · [Checks](../tasks/00148-summary-content.json) · [Makefile](Makefile)

Does Cross predict better with summaries of its own earlier text than
with real summaries from unrelated stories at the same positions?
Compare intact, erased and donor summaries on the same 8,388,608 report
targets for each verified [F156](../00156-story-normalized/README.md)
and [F157](../00157-story-normalized-long/README.md) Cross start. Keep
every weight frozen. Each donor is reused 16 times. Check the paired
effect by report block and by donor.

The primary question concerns a penalty of at least 0.005 bits/byte
on both 8,192-byte starts. Swapping keys and values preserves available
positions but can change attention probabilities.
