# Task 00503 · Can six visual slots resist irrelevant flashes?

[vm487](../00487-cursor-patches/README.md) recovered every physical
event by keeping the four groups farthest from their half's mean.
Directional lamps made the rare events conspicuous. Test whether
irrelevant changing pixels steal those four places, whether a local
time filter helps, and what happens when the nuisance lasts as long
as a real command. This measures offline allocation of a fixed
number of slots. A lossless history already fit inside 24,592 bytes
in vm487. Check the actual full lengths here too.

## Matched observations

Keep [task 00502](00502-cursor-patches.md)'s source SHA and physical
readout. Use all 288 held mazes with the original two orders, both
64-frame packings, both strata and all overlaps. No new gameplay,
learned vision, training, policy rollouts, GPU or closed exam.

Make three copies of every observed history.

- **Clean** is unchanged.
- **Single** adds eight isolated white flashes, one frame each.
- **Paired** adds four two-frame flashes. This matches total changed
  pixels and challenges the assumption behind the time filter.
  Duration, count and placement all change together.

Each flash fills rows [0,4) and columns [8,56) with 255 above
the lamps, outside all game fields. For width w in {1,2}, seed a
NumPy default_rng with 50300 + w. In archive order, for each maze
draw k = 8/w distinct integers from [0, 57 − w − (w+1)(k−1)).
Sort and add 8 + (w+1)i to each draw at zero-based rank i.
These are the start frames in [8,64), separated by at least two
unlit frames between bursts. Use the same timeline for both
orders and packings. Never look at game events when drawing or
redraw coincidences. Flash times stay fixed when events swap.
The two orders still contain the same physical events, although
the flash may change the multiset of complete images.

## Policies

Each competing policy reserves 24,592 bytes for six four-frame
slots and 16 time addresses. Keep four individual groups anywhere
among 16 and one remainder mean per half. Use the original
observations for the stored slots, **including all flashes**,
with ties-to-even rounding and vm487 patch transport. All scoring
transforms below apply only to selection. For ranked policies,
keep the four highest scores with ties going to earlier groups.

- **Raw** is vm487 Adaptive. Score each group by the sum of squared
  pixel deviations from its original half's mean at corresponding
  within-group times. Multiply deviations by eight before squaring.
- **Median** is the primary candidate. Take the median of the previous,
  present and following frame at every pixel, crossing group and
  half boundaries within the observed 64 frames. Repeat the edge
  frame at each end. Feed the result into Raw. This uses no
  indicator location. Isolated changes may be lost if they matter.
- **Balanced** tests a second idea, limiting the influence of
  repeatedly changing patches. Sum Raw's squared deviations over
  each spatial 4 by 4 patch and all four frames in the group.
  For each patch divide its group energy by its total across all
  16 groups, giving zero when static. Scale each fraction by 2^30
  and floor it before summing across the 256 patches. This caps
  each patch's total contribution, while a large object can
  still change many patches.
- **Mask** is privileged. Zero the known indicator area for scoring
  only, then use Raw. Require identical routes to Raw on Clean.
- **Random** uses a uniform four-group draw across all 16. Take
  the first four indices of one permutation per maze in archive
  order from default_rng(50303). Reuse it across conditions,
  orders and packings.

Full preserves all 16 groups for admission, with the original
65,552-byte padded record. Report reserved and actual bytes per
record, including lookup and bit masks. Report elapsed time for
selection, storing, loading and reading. These policies inspect
the whole history before choosing slots. No gain in runtime or
byte efficiency is assumed.

## Admission and stopping

Repeat the vm487 admission and damaged controls on each condition.
Require exact direct pixels in both packings, unchanged physical
reads on all 64 frames, identical schedules across orders, exactly
eight changed frames per flashed history, unmodified pixels
elsewhere, and examples of flashes both coinciding with events
and away from events. Check layout identity, object and action
accuracy, overlap, phase, order and alignment. Stop on failed
admission, changed inputs, nonfinite values, packet overflow,
verification error or 30 CPU minutes. No compressed evaluation
until admission. Independently verify schedules, packet contents,
routes, physical readouts, counts and conclusions.

## Decision

As in vm487, require all 56 requested frames physically correct
in both orders and both packings to count a maze. The bar and
lamp texture are outside the physical score. Report them separately
where relevant. Count crowded and spread mazes out of 144 each.
By packing report event retention, physical errors and allocation
to groups with events only, flashes only, both or neither. Count
fully reconstructed flashes separately from the game score.

The primary comparison is Median on Single. Require Clean Raw
and Mask to recover 144/144 per stratum to reproduce the setup.
A distraction is demonstrated if Single Raw loses at least 29
mazes per stratum relative to Mask. Call Median successful if it
recovers at least 137/144 on Clean and Single in each stratum and
beats both Raw and Random by at least 29 on Single in each.
A loss of more than seven Clean cases in either stratum is
negative. If the distraction is demonstrated, a tie or loss
against either comparator or fewer than 72 recoveries in either
Single stratum is also negative. Other shortfalls are inconclusive.
Apply the same descriptive criteria to Balanced and Paired,
keeping the primary verdict fixed. A success on Single alone
supports only suppression of isolated transient changes.
