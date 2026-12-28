# c/00086 · Can readers build a shared layer from scratch?

**In progress · 28 December 2026** · [Plan](../tasks/00077-shared-pairs.md) · [Reproduce](Makefile)

Test whether readers can pool demand for pairs of inputs,
learn both layers with only upper correctness feedback and
save sender calls at equal accuracy. Compare demand with
shuffled counts, private partitions, private copies of the
chosen pairs and direct four-bit tables. Reuse four C84
walks, add two fresh ones and check frozen substitutions.
