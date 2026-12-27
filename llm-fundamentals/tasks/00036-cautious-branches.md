# 00036 · Can a rare ending be trusted less?

**2026-12-27** · [F00049](../00049-cautious-branches/README.md)

F00048 let a single training window halve the parent's probability at one
level. The same rare example could appear at all eight nonempty suffix
lengths. If all eight gave the same contradiction, the shorter prediction
would keep only 0.39% of its initial mass. Try a single change to the weight
on the parent distribution. Replace D by 8D in the mixing rule at every
depth. A singleton keeps 8/9 of its parent's probability in this case,
leaving 39% through eight levels. No sweep.

Use the same training windows, tests, order, branch counts, storage,
early stop and twelve mixed comparisons as F00048. Reproduce F00048
for the old scores. Require the final one-pass eight-letter tree to
improve on S by at least 0.10 bits per character without costing more
than 0.05 on G compared with F00048. Test this even if the initial
gate fails. A recommendation over the neural memories additionally
requires passing F00048's full mixed criterion. Recompute the flat
controls exactly and compare independent probability distributions at
the same raw text positions. Stop for discrepancies and preserve any
failed criteria. This is a targeted check on development data.
