# F161 · Can full channel mixing keep pooled attention competitive at 8k?

**Planned · 29 December 2026** · [Plan](../tasks/00149-tree-long.md) · [Admission](../tasks/00149-tree-long.json) · [Makefile](Makefile)

Train normalized Tree on the exact [F157](../00157-story-normalized-long/README.md)
2 × 8,192-byte stream for 100k updates. Compare all final report targets
against verified Dense and Cross starts. Begin with 1461. Only add 1462
if the first fit stays healthy and the buffered cost fits. Tree trains
on the 4090 and the comparison fits used the 3090. Use [F159](../00159-normalized-cost/README.md)
for speed on a common device.
