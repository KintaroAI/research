# F233 · Which layer loses the distant name?

**Planned** · [Design](../tasks/00221-fold-depth.md)
· [F228](../00228-fold-scatter/README.md)

Restore one full causal attention layer at a time in Fold128
and compare with restoring all three early layers. Measure
recovered pair choices, losses and ordinary text costs on both
frozen starts. Full attention is a quadratic diagnostic.
