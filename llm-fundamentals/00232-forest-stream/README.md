# F232 · Can Recent stream with one merge per retired block?

**Planned** · [Design and thresholds](../tasks/00220-forest-stream.md)

Test one-byte decoding with the fixed Recent policy, dropping both
children after a merge. Compare every logit against the parallel
implementation. Measure KV storage and throughput against cached Dense.
