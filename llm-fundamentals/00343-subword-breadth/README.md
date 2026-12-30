# F343 · Spend 1,024 bytes on a wide or a precise tree?

**Planned** · [Plan](../tasks/00331-subword-breadth.md)

Freeze both [F324](../00324-subword-deepcopy/README.md) trees. Read
one 256-ID message at FP16 or several smaller ones using the same
number of bytes. The main test is whether two 128-ID messages at eight
bits each can preserve at least 90% of the text. Extend to 512 IDs by
grouping if this comparison passes.
