# 00011 · Which old parts can still work with the new model?

**2026-12-27** · [Experiment 00024](../00024-module-cross/README.md) · CPU evaluation only

After the switch to stories, [F00022](../00022-tiny-experts/README.md) lost more than
1.6 bits per byte on Shakespeare in every continuing model. Restoring the old expert
choices helped some of them. Can restoring the old weights of a single part do more?

## Comparisons fixed before evaluation

Use the four F00022 models trained on both corpora. Take checkpoints at 1,536
Shakespeare updates and after the following 2,048 TinyStories updates. Within each
model independently, cross all eight ways of choosing old or new weights for three parts.

| Key | Parameters |
|---|---|
| E | Tied input and output embedding plus learned position vectors |
| F | Both projections of the middle feedforward bank, including the dense control's bank |
| R | Remainder, including all attention, all normalization and the other two feedforward blocks |

Use the same F00022 open probes, 65,536 targets per corpus. Use CPU FP32 with at most
eight threads. Compute the natural route for each combination. Measure bits per byte
(BPB) and top-one accuracy with learning off everywhere. No optimizer state, training
data or domain identity participates in prediction. Measure Shakespeare improvement
and TinyStories cost relative to the final model. Report the fraction of the gap to
the Shakespeare checkpoint closed without clipping negative values.

On the first 8,192 Shakespeare targets only, repeat the original route intervention
for the three routed models. Force the expert indices saved before the switch, first
with all final weights and then with F alone restored. Compare each with its natural
choices on the same subset. This checks whether forcing choices has a different effect
once the original projections are present.

## Checks and decisions

- Check the disjoint parameter partition, checkpoint and probe integrity, causal
  masking, bits conversion and forced-route alignment. Stop before evaluating hybrids
  if either intact endpoint differs from F00022 by over 0.005 BPB or 0.2 percentage
  points of top-one accuracy. Stop on missing or nonfinite values.
- Check whether R alone recovers at least 0.10 BPB more than F alone in at least
  three of four models. This would favor testing the shared layers next. Report E too.
  An individual component that recovers at least half the lost Shakespeare BPB is
  interesting even if restoring it hurts TinyStories.
- Flag a mixed model for follow-up if it recovers at least 80% of lost Shakespeare
  BPB and gives up at most 0.10 BPB on stories. Report all combinations regardless.
- This is a compatibility test, not a localization proof. Modules have unequal sizes,
  can co-adapt, and share computation. These are the same probes used to diagnose the
  original failure. The study cannot establish a new training method or generalization
  from one seed. No new seeds or training runs.
