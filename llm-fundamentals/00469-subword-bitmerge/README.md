# F469 · Do learned bits compose recursively?

**Planned** · [Plan](../tasks/00457-subword-bitmerge.md)
· [Gates](../tasks/00457-subword-bitmerge.json)

Train one binary merge on pairs of 28-bit messages, then
reuse it on four leaves. Hold the 28-byte delivered packet
and 16 reader positions constant. Compare true pairs with
recent-only, mismatched, frozen and direct alternatives.
