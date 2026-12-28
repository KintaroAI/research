# F00129 · Can one learner invite only part of a second one?

**Plan · 28 December 2026** · [Report](../00129-compact-split/README.md)

[F125](00113-rolling-loss.md) promoted a full second model
without an announced arrival in all six original mixtures.
[F126](00114-choose-style.md) found three sets of private
weights that passed on two earlier streams with a supplied
split. Both experiments are still being repeated. Can the
two mechanisms work together? The shared weights are moving
before the split, so a saved subset will have to work with
a slightly different model when it joins.

## One deployment change

Use the two F125 starting states, all three timing conditions
and the same controls. This is a single seed with two training
histories. Use no previous assignments, source labels, onset
times, replay, closed exam or feedback from probes. All arms
train the complete learner until the F125 Rolling trigger.
Copy only the designated parameters and their Adam moments
and clock every 64 passages. Check the most recent 32 against
the previous 256 suffix losses after each completed passage.
Keep F125's threshold, step size, clipping and causal scoring
without tuning. Before each snapshot discard the previous one.

After a trigger freeze the current values of the shared
weights and remove their optimizer state. Branch using the
most recent private snapshot on those shared weights. Retain
the current private subset and moments on the first path.
From the following passage deploy an equal mixture reset
each suffix and update only the predictor that did better
on the previous full 128-target forecast after observing
those targets. Ties go to the moving copy. No release.

Compare two preselected subsets against the full Rolling
trajectories. **Interface** is the smallest group that passed
F126, feedforward layers plus position embeddings, tied
character weights and final normalization. **Late** had the
smallest worst loss gap in F126, feedforward layers plus
attention in the last block. Both still require two forecasts
after the split. Do not choose separately by history. Charge
for snapshots and everything kept between steps, excluding
activations, temporary tensors, scalar clocks and probes.
While watching, count 3(W+P) float values for W weights plus
P private backups with moments. After branching count W+5P
during training and W+P at inference. The full comparison
uses 6W and 2W after branching.

## Decision before fitting

Require exact pre-trigger predictions, states up to the
same alarm, inherited optimizer slots and frozen shared
storage with no duplicate. Repeat the F125 gates separately
on both prior orders, Early, Late and Fresh. Control alarms
keep using the identical single learner from F125. Cost and
timing cannot improve over full Rolling on these trajectories.
Require the same timing (within 128, no false alarm), gain
on Shakespeare by end of mix, retention through return, story
stability, comparison with Single and Permanent, including all
four live comparisons. All margins are the same 0.03 bits per
character. Use the same six checkpoints, 506 open passages
per source. In addition require matching Rolling within
+0.03 at both endpoints on both styles, during the mix by
style and overall and on returning stories. Report first
and last 256 Shakespeare costs separately.

Require all six cases for each candidate, at least 15% fewer
deployed weights and 15% fewer training values both during
monitoring and after promotion. Prefer Interface if both pass.
Compare roles, flips and actual update allocation. Distinguish
a slow start from damage after the change. These are paired
tests on reused streams. A passing pair needs an independent
initialization and unfamiliar material.

Verify from saved trajectories and checkpoints. Repeat from
the independently reproduced F125 inputs. Stop on chronology,
identity, data, budget, storage, finite score or repeat errors.
