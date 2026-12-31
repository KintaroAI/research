# F499 · RecSA inside the same frozen 4K reader as the offline screen

[F496](../00496-subword-replay/README.md) substituted a binary
search tree inside F435 DenseLong. What happens when the same
frozen model instead uses the eight-way attention from
[F415](../00415-recsa-pool/README.md)? Can we account for
some of the cost by preserving the dense positional coordinates
and giving each unopened group its original multiplicity?

## Freeze the model

Use the F496 FP32 setup, 16 open report windows and all 65,536
targets. Also measure the 128 matched F431 Lead 4K name pairs.
The extra text precedes both mentions. The unmodified 4K reader
has a signal here. Require 64 paired wins at preflight. Keep
the result on interruptions separate. This experiment asks
whether a replacement retains dense competence. It has no
training, uses no location hints and does not select weights.

## Components

All tree arms use chronological groups of eight, always open
the current group and open up to eight parents per level per
head. Compute one attention mixture over the final partition.
Use the F415 PyTorch scoring implementation and identical
candidate selection for all arms. Keep original positions when
restoring temporal groups. Exercise the following six arms.

* **Rank** uses the original rank within each level and
  arithmetic mean keys and values. No learned poolers.
* **Pooled** uses F415's pretrained key poolers and the
  original rank convention. These poolers were fit to F258
  before the 4K continuation. This is an explicit test of
  transfer from an existing checkpoint.
* **RankCount** adds log of group size to each remaining
  summary score in Rank. This changes only how contributions
  combine at a given attention input.
* **Absolute** applies the dense position rotation to the
  queries and keys **before** computing the means. Preserve
  that score at every level with no second rotation. This
  changes both selection and value weighting.
* **AbsoluteCount** adds the same multiplicity adjustment
  to Absolute. Rotated key means and softmax multiplicity
  match the conventions used in F496. The budget, branching
  factor and exact local range still differ.
* **Adapted** applies original Pooled to F435 LearnedLong
  instead of DenseLong. This reports an already adapted
  model as a diagnostic. All other arms, including the
  unmodified Dense reference, share exactly one set of
  Transformer weights.

At the end of 4K three levels each score 64 candidates.
The mask reads 64 individual IDs and up to 112 summaries.
Count actual candidates and summarize ordinary costs, paired
wins, correct first choices, and top-choice changes against
unmodified Dense. No claim for speed or equal work with F496.

## Decisions

On the same 16 rows and fixed 128 stories, bootstrap paired
differences with replacement 5,000 times using seed 4991.
The primary test is whether AbsoluteCount improves on Rank.
Require at least .05 bits saved per target with a positive
lower bound and at least 90% of Rank's name wins. Report
separate paired improvements for the two changes and their
combination. Also apply F496's replacement guards to each
arm independently. Require upper bounds under .02 extra bits
per subword and .005 additional error rate versus Dense.
Require at least 90% of Dense's strict name wins. A point
miss is negative. An interval miss alone is inconclusive.

## Verification

Bind F415, F431, F435 and F496 source and parameter digests.
Reproduce the original dense losses, choices and the 128 F431
placements. Check the unchanged operator against F415 on
supplied arrays and test the alternatives against an independent
direct softmax under full opening, repeated keys and invisible
future edits. Check complete partition of each visible prefix.
Save all word losses, first choices, answer scores and work counts.
Repeat in a fresh process and audit sources, paired windows,
work, scores, intervals and decisions independently on CPU.
Keep the closed exam sealed.
