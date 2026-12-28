# F00122 · Which learner gets Shakespeare?

**Plan · 28 December 2026** · [Report](../00122-natural-practice/README.md)

[F121](00109-teach-residual.md) tests a particularly easy
cue for splitting practice. Word reversal on top of a repaired
spelling change was very costly to a frozen story predictor.
Will either update rule still help with real writing styles
and ordinary spelling? F121 is still running. Reuse its exact
schedule, initial conditions, ordinary examples and controls.
Replace the rarer input. This test changes the material, so
do not ascribe differences to the amount of surprise alone.

## Inputs

Use F111 Most after 32,768 GPT-3.5 TinyStories (H) passages in
each prior order, seed 2701. Use no original specialists. The
two copies start identical, including optimizer clocks and
moments. Keep H in its natural spelling and replace the 2,048
exception positions in the 8,192 passage mix with previously
unused Shakespeare (S) from F101's Gutenberg text. Continue on
4,096 new H passages without S. One update per completed passage,
with no earlier examples replayed. Supply the opportunity to
branch at the beginning. Forgetting here means losing what the
system can do after the mixed period. Both sources have been
seen by the earlier lineage, although the selected story child
has had a long gap since the earlier S practice opportunities.

Regenerate the common F121 rows from the F109 and F120 archives
and require identical indices and schedule. Retain its 506 H
test rows in ordinary spelling. Reserve 506 more unseen S
passages for testing. Use shuffled aligned blocks of 129 bytes
after the same normalization as F107, with NumPy seed 1222701.
Screen S against the whole local Tiny Shakespeare file, F109
prior exclusion set, all F109 H practice and probes, and all
previous selections in this draw. Require no 48-byte shared
piece. Keep the closed exam sealed.

## Same training rules and one diagnostic

Use the F121 CPU models, optimizer and effective rate 0.0001.
Train Hard, Winner, Lag and Single on the same observed stream.
Hard assigns to the second copy above the earlier mean plus
three sample standard deviations on the first copy's last 96
targets. Freeze this reference from F120's earlier 256 ordinary
H rows. Winner trains whoever predicted the whole passage
better, with ties to the first. Lag uses the preceding Hard
decision, initially first. Single always updates its only copy.
The old letter map is unnecessary on either source.

Add **Source** as an offline check of whether a manually
specified division of labor helps. Give it the evaluator's
S bit only when assigning the update after observing the
passage. Only S updates the second copy. This is a diagnostic,
not a deployable rule or an upper bound. All other methods
must have no access to the S bit or clock for decisions.
Every two-copy method deploys the same equal-weight mixture
reset before each suffix, using the preceding characters and
adapting after every true target. Score before each update.

## Decision

Report H and S loss in bits per character on the final 96 of
128 targets at 0, 256, 2,048, 8,192 and 12,288 passages. Score
live mix, each source in the mix and return. Report first
and last 256 S passages, practice by source and by copy, costs
and separate learner losses. Count single forecasts and
training assignments, including inactive copies.

Require both orders separately and use 0.03 throughout,
following F115 and F121. Apply these criteria to Hard and
Winner independently.

1. Require at least 0.03 S improvement from opening to 8,192,
   at most +0.03 H versus opening at both endpoints, and at
   most +0.03 S loss after its absence from the 8,192 score.
2. Require at least 0.03 better final S than Single without
   over +0.03 final H cost to credit a split. Also require
   at most +0.03 versus Single on the live mix, each live
   component of the mix and the return. If only retention
   improves, report the price.
3. For a targeted assignment claim require the same first
   criterion, final S better by 0.03 than Lag and final H
   within +0.03. Lag matches Hard's counts only. Compare both
   methods with Source on each final and live score within
   +0.03. Compare Hard with Winner as in F121. If both match
   Source and neither leads on S by 0.03 in both orders,
   prefer the rule needing no calibrated loss reference.
   If a method erases S, identify whether its assignments,
   individual forecasts or access are limiting.

Stop for overlap, budget or clock errors, test feedback,
nonfinite loss, inherited state or schedule mismatch, or
failed verification. Independently check the forecasts,
assignments, costs and scores. Repeat from reproduced
inputs and require exact logical agreement. Archive logs,
data, viewer and checks. These are paired orders with one
seed and a single interleaving. Do not generalize to
discovery of new skills or a decision to branch.
