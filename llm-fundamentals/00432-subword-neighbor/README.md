# F432 · When should a search check the passage before each match?

**Planned** · [Plan](../tasks/00420-subword-neighbor.md)
· [Gates](../tasks/00420-subword-neighbor.json)

A small cosine margin could mean that a match needs context.
When uncertain, spend the last 96 scores checking chronological
neighbors instead of more distant candidates. Measure the next
32 subwords against fixed, randomized and damaged controls.
