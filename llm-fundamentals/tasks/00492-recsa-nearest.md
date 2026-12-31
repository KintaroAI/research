# F504 · Preserve recent detail inside a position-corrected tree

The preliminary [F499](../00499-recsa-swap/README.md) AbsoluteCount
result kept 78 name preferences at a forecast cost of 2.09559
bits versus Full at 2.05126. [F427](../00427-recsa-local/README.md)
reserved nearby slots during adaptation with a different position
system. Check the technique under F499's direct frozen substitution.
Keep the same weights throughout. Only change priority at the two
search decisions. Never change the softmax on returned groups.

## Prespecified comparisons

Use the 16 F496 open report windows, 65,536 targets, and all F431
4K intact pairs with the same alternatives and distant filler.
First verify F499's archived comparison by recomputing the complete
8-opening control. Use the original absolute rotation, means of
rotated keys and unrotated values, plus group size in the attention
weights. Eight children per parent. Always open the present path
and keep all final candidates in chronological order.

* **Search8** is AbsoluteCount. At either level, open up to eight
  groups, starting with the current one and filling free places
  by key score. Use F499's exact control outputs.
* **Near4** reserves four of eight positions at each level for
  the latest groups including the current one. This is primary.
* **Early4** reserves the current and up to three earliest groups.
* **Recent8** takes only the latest eight groups, still scoring the
  same candidates. Summaries of all other branches still contribute.
* **Search16** opens up to 16 groups at each level, including the
  current one. **WideNear8** reserves eight of these for recent groups.
  Compare these only at their larger budget as a separate test.

Charge all scored groups even if reservations dictate the choice.
At 4K the last query sees 64 + 64 + 64 scores at width eight and
64 + 128 + 128 at width 16 per head. Compare actual counts and
present average numbers of exact reads. Record exact group addresses
at the paired questions without using the cue as input to selection.

## Decisions

Require Near4 to save .01 bits over **both** Search8 and Early4
with positive lower paired bounds and to solve at least 90% of the
same 78 pairs solved by Full. Unlike a count-only test, require the
intersection. Apply the same saving and intersection test to the
wider reservation against Search16 alone. Separately score every
candidate as a practical replacement. Require upper bounds below
.02 extra bits and .005 excess first-choice error over Full plus
the same matched-pair intersection. An interval miss alone is
inconclusive and a point miss is negative. Use 5,000 paired 95%
percentile resamples over whole windows or stories with seed 5041.
Report strict pairs, overlapping wins, opening the correct group
on both edits in any heads, and full-vocabulary first choices.
These are repeat probes of nearby evidence in clutter. No speed
or longer-distance inference and no selection on the closed exam.

## Controls

Compare outputs against prior source hashes, the dense terminal
weights and F499 reference arrays. Confirm recent and early choices
against a literal ranking loop. Check the broad and narrow scores
and coverage on every validation prefix, causality under suffix edits
and equivalence of repeated groups with constant key scores. Stop on
an altered anchor, missing history, invalid choice, nonfinite cost
or inconsistent budget. Recreate the comparisons in a fresh process,
audit on CPU and retain the raw arrays.
