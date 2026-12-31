# F510 · Can a frozen reader use the old words if we show it where?

[F506](../00506-recsa-aging/README.md) Age4 retained 77 of Dense's
78 intact name preferences but no interrupted pairs at 16K. In
[F438](../00438-recsa-force/README.md) a different learned search
reader solved 45 interrupted pairs at this length under forced
routing. Test access and apparent distance separately on Age4.
This deliberately gives the location of a useful token to the
model. It cannot establish a way to find that token.

## One question, four interventions

Use the same 128 open Gap16K stories, both name edits, original
DenseLong weights and F506 precision. Each cue sits in a mean over
512 IDs, with prior weight eight. Only at the question, in every
head of all four layers, remove that one mean and show eight exact
keys and values with prior one each. Omit the other 504 positions
in that group at this query. Leave every other item unchanged.
Prior mass stays fixed, attention after scoring can change. All
preceding states and their old summaries come from ordinary Age4.
Each variant evolves its own question state through all layers.

* **Age4** is the unchanged reader.
* **TrueOld** shows the aligned block of eight containing the cue
  at its original absolute rotary positions.
* **WrongOld** takes the group 64 places away by flipping bit six
  of the aligned start within the same mean. Give it the identical
  rotary slots of TrueOld.
* **TrueNear** and **WrongNear** repeat those two interventions
  after advancing the virtual key positions by 15,360. This restores
  the original pre-interruption distance for the cue. These virtual
  positions can coincide with existing local keys. No local word
  is removed. Values and hidden states retain their real context.

The control may contain the candidate names or carry cue information
indirectly. Count candidate overlaps and any group straddling the
interruption. No access to the answer during attention.

## Decisions and checks

A strict pair requires correctly favoring each candidate under its
own edit. For **TrueNear** (primary) and **TrueOld** separately
require at least ten net pairs above both Age4 and the corresponding
wrong address, with positive lower paired 95% bounds on both gains.
For a position effect require ten additional wins for TrueNear over
TrueOld and a positive lower bound on both that gain and the
difference of true versus wrong gains across positions. A point
miss is negative. Uncertainty alone is inconclusive. Report pair
counts, full vocabulary first choices, preference shifts in bits
and attention at the target offset. Use 5,000 bootstrap draws of
complete paired stories, seed 5101. Secondary contrasts are exploratory.

Require exact reproduction of F506 Age4 scores and choices on Gap
and Lead, all 128 eligible addresses, and a positive intact control
of at least 71 overlapping 4K Dense wins. Check age, mass and source
membership, independent literal attention with temporal rotation,
future edits, eligibility and threshold arithmetic. Stop on a broken
anchor, causality failure or nonfinite result. Recalculate all
forecasts in a fresh process and audit placements, summary weights
and decisions independently on CPU. No fitting or closed exam.
