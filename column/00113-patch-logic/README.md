# c/00113 · Can tiny attention cells pass a visual distinction to another plane?

**In progress · 2026-12-28** · [Plan](../tasks/00104-patch-logic.md) · [Makefile](Makefile)

Try two layers of tiny shared cells. The first looks at every pixel in
overlapping 16 × 16 patches. The next compares the learned messages to
predict whether two distant markers differ. Score independent marker
placements and break one connection per comparison. Control for the
initial contrast bias and for using a simple affine patch projection.
The [prerequisites](../tasks/00104-patch-logic.json) must pass before training.
