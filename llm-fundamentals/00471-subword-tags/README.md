# F471 · How many subwords does a stable address need?

**Planned** · [Plan](../tasks/00459-subword-tags.md)
· [Checks](../tasks/00459-subword-tags.json)

[F457](../00457-subword-reindex/README.md)'s separate lexical
index kept messages accessible at almost the cost of storing
the text. Test a fixed small number of subword IDs per passage.
Compare keeping them from the start and rebuilding them from a
later reader's output, including the damaged Latest path.
