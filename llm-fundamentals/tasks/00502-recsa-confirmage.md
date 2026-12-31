# F514 · Confirm age 128 on the other 384 stories

In the first [F511](../00511-recsa-fixedage/README.md) panel, shifting
a supplied group to begin 128 tokens before the question recovered
90/128 pairs. Age 256 solved 39. Age 128 was exploratory. Test
this one candidate on the other 384 open stories, which have
already been used with age 256 and the original time hint. This
checks transfer of the selected age, with no claim of a sealed test.

## Fixed setup

Use exactly F511's other panel at 16,384 IDs. Give F506 Age4 the
correct eight-token group at virtual slots q−128 through q−121 in
all heads and layers only at question q. Compare the group 64 IDs
away from flipping bit six of its original start. Match all eight
slots and prior weights. Keep Age4, TrueNear (restoring the original
story distance) and True256 from F511 as references. Only the two
age-128 conditions are new.

## Decisions

For confirmation require **all** of the following.

* At least 30 net paired wins for True128 over both ordinary Age4
  and Wrong128, with positive lower bounds against both.
* At least 80% of the **same** TrueNear wins by intersection.
* More wins than True256 with a positive paired lower bound.

A point miss is negative. A miss only on uncertainty is inconclusive.
Require strict preference on both edits. Use 5,000 paired percentile
bootstrap draws over complete stories, seed 5141. Report retained
wins, full vocabulary first choices, attention on the cue slot,
changes versus both references and full pair counts separately.
Neither the address nor the time to supply it is inferred here.

## Controls

Bind the verified F511 forecasts and earlier sources. Confirm the
384 assignments, disjoint original stories, source slots, edits,
prior, rotation, virtual age and suffix isolation. Replay TrueNear
and True256 exactly before the new comparison. Stop on a mismatch
or nonfinite score. Require exact fresh-process verification,
independent CPU accounting and the suite. No training, additional
age trials or closed exam.
