# 00040 · Can the first skill survive 6,656 excerpts away?

**2026-12-27** · [F00053](../00053-long-absence/README.md)

F00045 started with one Transformer, detected a change from prediction
errors alone and began using two models. Its live model learned the new
source. The second model kept the old skill accessible, though one order
missed the gain over always updating Live by 0.00125 bits per byte. That
study brought the old skill back after only 512 excerpts. What happens
if the new source occupies both predictors over a longer absence?

## Extend only the novel period

Recreate F00045 from the saved autonomous split for SG and GS. Verify the
same 512 initial novel updates, scores, assignments, parameters at 512
and held-out probes. Extend the novel period by 6,144 more single-excerpt
updates, precisely one pass over the corresponding F00033 training text
with the first permutation from its original training schedule. The
starting model has seen only the other source. These data are fresh for
this trajectory. They have appeared in other experiments. The initial
context byte in each window comes from the same source and targets are
disjoint. The eight return visits then follow the exact F00045 sequence.

Keep the same prediction filter without resets, architecture, optimizer
state, learning rates and first split. **Winner** assigns one update after
each excerpt to the branch with higher likelihood. **Fixed** always
updates Live, leaving the average frozen. Its live branch is also an
exact single-learner control as the mixture cannot affect learning in
that arm. No extra datasets, training buffer or label-based branch choices.

## Test before showing the old skill again

Measure both individual learners and the pair on the same four open probes
at 512 and after 512, 2,048 and 6,144 additional novel updates. Check again
after all 512 return updates. Require the following for Winner in both
orders at the end of the absence and after returns.

* At most 0.03 bits per byte worse than the original familiar learner on
  either familiar test. Compare the pair against the model just before the
  original change in F00045.
* At most 0.03 behind Fixed's paired predictions on either novel test.
  At the end of the absence only, require improvement on both novel tests
  of at least 0.10 versus Winner at 512 novel updates.
* Over all eight return visits require a gain of at least 0.03 against
  Fixed's Live by itself. Report the separate comparison with Fixed as
  a pair, including F00045's original 0.03 criterion.

Score all excerpts before learning, retaining the prediction history
through the first return. Count assignments to Saved and switches during
the extra absence. Report how much each branch retained and learned.
Stop the competitive arm at an intermediate check if familiar damage or
novel penalty crosses 0.15. If Fixed itself loses over 0.15 on either
novel test versus its 512 point, terminate that direction. Require
exact trajectories and replay verification. Keep stopped arms as failed.
All decisions are at a single seed. No tuning or additional practice.
