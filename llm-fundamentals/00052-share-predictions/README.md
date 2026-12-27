# F00052 · Can the Transformer help the tree at a change of text?

**Planned · 2026-12-27** · [Plan](../tasks/00039-share-predictions.md)

Give [F00050](../00050-new-passages/README.md)'s frozen tree 75% of the
prediction and the joint Transformer 25%. Test whether sharing improves
next-character predictions when visits change after spaces. Compare with
the original streams, each predictor alone, an equal mixture and weighting
by previous errors. Hold the texts and the order of source visits fixed.

Run `make test run verify page` with the earlier archives under `ROOT`.
