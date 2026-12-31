# F511 · Does a supplied memory need the original time gap?

[F510](../00510-recsa-reopen/README.md) found 70 strict wins out
of 128 when we supplied the correct old group and advanced its
positions by the exact interruption length. Can a single fixed
distance serve many stories without knowing where the break was?

## Keep the same read

Freeze the same Age4 reader. Reuse all F510 open 16K Gap questions
and both edits. Change only the virtual positions. At the final
question q, the eight supplied keys take slots q−A through q−A+7,
regardless of their real location or the cue's offset within the
group. Compare the correct aligned group with its F510 displaced
control under identical virtual slots. Prior weight stays one per
key and the other 504 items in its summary stay omitted here.
These locations can overlap existing keys. The reader still needs
the privileged identity of an earlier group and the query time.

* Primary A = **256**. Report exploratory ages 128, 512 and 1,024
  separately on the same 128 pairs. Do not switch the primary.
* Confirm **only 256** on all 384 other open stories from
  [F494](../00494-recsa-delegate/README.md). Use the full 15,360
  interruption IDs and placements stored in
  [F452](../00452-recsa-unseen/README.md). F494 used the first
  3,072 of these. Require no overlap of story indices. Run the
  confirmation regardless of the primary outcome. These stories
  have been used before with other readers.
* Keep the unmodified Age4 and the exact original-distance TrueNear
  from F510 as references. Reproduce both on the 128 pairs and
  calculate both afresh on all 384 during qualification. Require
  TrueNear to solve at least 120/384 and exceed Age4 by 90 before
  testing fixed distances. Do not filter individual stories.

## Decisions

Count a pair only if each edit strictly favors its own answer.
Test access and retention separately on each panel. For access
require at least ten net wins per 128 stories over both the
unmodified reader and the wrong address with positive lower
bounds on both gains. A point miss is negative. A miss only on
the interval is inconclusive. For retention require at least
80% of the **same** TrueNear wins on that panel. Require both
tests in both panels to call age 256 a confirmed replacement for
the exact time hint. Report full-vocabulary first choices, offsets,
attention, gains against TrueNear and both controls. Use 5,000
paired percentile bootstrap draws over stories, seed 5111.
No inference about discovering the correct address or question.

## Verification

Bind F452, F494, F506 and F510 and reproduce the old questions,
ages and answers. Check cue spelling across optional leading
spaces, all temporal and source bounds, the eight-slot prior and
a literal phase rotation for each age. Check future-edit isolation
and strict scoring. Require a fresh-process replay of references
and comparisons and independent CPU checks of rows, addresses
and decisions. No training, closed data or speed claims.
