# F418 · Can a different Transformer use a summary to predict words?

**Planned** · [Plan](../tasks/00406-subword-bridge.md)
· [Setup](../tasks/00406-subword-bridge.json)

Test frozen writers with and without hidden prediction. Only a
new two-position adapter learns to talk to a frozen language model.
Swap the messages while preserving the last two subwords to tell
whether earlier evidence helps beyond an obvious join.
