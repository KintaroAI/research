# F248 · Retrieval, ordinary quality, speed and memory on one BF16 reader

**Planned** · [Design and thresholds](../tasks/00236-path-deploy.md)

Test [F245's trained readers](../00245-path-combined/README.md)
on the same 256 pooled name cases and 32 ordinary passages,
using [F244's BF16 implementation](../00244-path-precision/README.md).
Use the same captured 8K graph for scores and speed on the 3090.
Measure each reader's memory footprint in isolation.
