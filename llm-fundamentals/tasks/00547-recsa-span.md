# F559 · Does a wider opening improve prediction at the same addresses?

[F552](../00552-recsa-grid/README.md) found the earlier passage on
67% of interrupted predictions but located only 488 of 3,702
measured word repeats in the eight opened positions. Test whether
more detail around that exact address helps the frozen reader. Do
this at the question only. Never change the locator or choose a
different hit. No extra lookups, temporal votes or training.

## Four readings of one address

Keep every reporting question from F552, 2,048 stories times
128 consecutive next subwords each in Interrupted, Removed and
Intact. Use the saved Fixed addresses, Age4 scores and exact same
open TinyStories histories. Maintain the same 96 older means and
640 recent slots including masking, except replace the one older
mean that contains the address. The query may see all real earlier
tokens. Never pass later targets to a current choice.

* Eight reuses F552 Fixed. The winning aligned group of eight
  appears at virtual ages 128 through 121, weight one each.
* Full takes the enclosing aligned 32 positions in chronological
  order. Keep the selected eight in exactly the same virtual slots.
  Shift each neighbor's key by the same amount. Give each position
  prior weight one quarter.
* Mean takes those same 32 keys, rotated individually before
  pooling, and values. Average in eight consecutive groups of
  four. Give each mean weight one.
* Stride takes the second position of each group of four with
  its original virtual timing and weight one.

Each intervention replaces exactly eight units of prior mass.
When the older mean covers fewer than 32 positions keep the
original eight for all methods. Count such cases. Verify all
groups lie entirely inside the chosen parent. All other reader
positions keep their original causal states. The reader still
uses F435 weights. Report both raw outputs and the F541 per-ID
.05-bit floor against Age4. All decisions use protected forecasts.

## Before comparison

Verify the existing F543 and F552 archives, including pilot
stories and all histories. Check all selected addresses, timing
and groups. Require the wider opening to be possible on at least
90% of queries per layout. Count how often the enclosing span
could include a measured repetition. Reproduce the earlier
supplied-address control on the same 64 pilot questions at
least .10 bits better than Age4 and Wrong. Check each reading
on hand-computed examples including short parents and edges.
Compare temporary reads with separate single-query calls at
every pilot offset in all layouts. Use F543's thresholds per
method and layout of maximum .25 logit, mean absolute target
cost difference .002 bits and first choice agreement 99.5%.
Report any drift. Require unseen suffix changes to leave all
earlier predictions unchanged and verify the F541 projection,
normalization and harm bound to 2 × 10⁻¹¹. Stop on failure.

## Paired decisions

Primary Full versus Eight, secondary Mean and Stride versus
Eight. Evaluate the same criteria separately for each.

1. Require at least .001 additional bits saved per subword
   on Interrupted. Subtract the corresponding improvement
   on Removed and require at least .0005 left. Both paired
   improvements must have positive lower bounds.
2. On both controls require mean extra cost versus Age4
   no more than .001 bits per ID, including upper bounds.

Point misses are negative, interval-only misses inconclusive.
Report paired Mean vs Full and Mean vs Stride as diagnostics.
Use percentile intervals of 5,000 paired whole-story triplet
draws with seed 5591. Include first choices, repeats, other
positions, worst losses and harms on stories, distinct memory
positions and attention slot counts. Distinguish width from
attention and actual implementation work. No speedup claims.
Archive compact evidence and fingerprints, replay in a fresh
process and recalculate geometry, outcomes, comparisons and
thresholds on CPU. This uses the same open F543 reporting panel
throughout. The closed exam stays sealed.
