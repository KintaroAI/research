# F00107 · Can a cheap selector assign practice?

**In progress · 27 December 2026** · [Plan](../tasks/00095-learning-routes.md) · [Reproduce](Makefile)

Continue learning from [F101](../00101-frozen-tree/README.md)'s four children
with the selector from [F102](../00102-flexible-routing/README.md) fixed.
We expect opening on uncertain excerpts to save prefix forecasts while keeping
quality within 0.03 bits per character of full competition in both orders.
Delay openings by one excerpt to test their timing. Cross both evaluation
routes with each set of weights to separate missed access from the effects
of different practice. Score new paired passages and both original skills
at six checkpoints over 4,096 updates.

**Run update · 28 December 2026.** SG reached 4,096 updates per arm on
the RTX 4090. Table assigned 1,124, 953, 988 and 1,031 updates to the four
children. GS is running on the same GPU. Comparisons await verification.

**Exploratory diagnostic.** After an initial look at SG we added a separate
check on the saved final losses. Hold each four-way winner sequence fixed
while changing weights. On access changes, count how often the selected
child descends from a parent trained on the passage's source. These labels
enter only after training and do not affect any planned decision.
