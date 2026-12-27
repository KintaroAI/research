# 00013 · Is the larger bank's retention gain repeatable?

**2026-12-27** · [F00026](../00026-second-seed/README.md)

[The first wide-bank run](../00023-wide-bank/README.md) passed the 0.05 BPB Shakespeare threshold
by less than 0.0001 with groups of 100 units. Check the decision with one more seed, 2702.
This varies initialization and the training byte order together, paired within the seed.
Use exactly the earlier [small](00009-tiny-experts.md) and [large](00010-wide-bank.md) runs,
including dense and fresh controls, data, probes, acquisition gates, and verification of each
endpoint. Restrict the decision here to ordinary predictions. No forced routing sweep is needed.

Call growth repeatable only if it passes all three thresholds for the **same** grouping on both seeds.

- Improve the final Shakespeare score by at least 0.05 bits per byte.
- Reduce the rise in Shakespeare loss by at least 0.05 bits per byte.
- Give up no more than 0.02 bits per byte on stories.

Also check the direction of the individual-unit versus group-of-100 difference for each corpus at
each bank size. Do not pick another seed, average away a failure, or infer significance from two seeds.
