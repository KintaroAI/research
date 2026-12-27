# F00062 · Can 20,000 tiny Transformers retain more than 200?

**Planned · 2026-12-27** · [Plan](../tasks/00049-private-transformers.md) · [Reproduce](Makefile)

Give every [F00042](../00042-small-networks/README.md) route a complete
private causal Transformer. Keep the same text, shuffles, local Adam
updates and growth decision. Compare held-out Shakespeare before and
after learning stories and check the final story loss too.
