# Task 00298 · Can an inferred hold fix the first displayed frame?

In [vm-00279](../00279-suffix/README.md) 1,819 of 1,826 joint mistakes happened when the board had just changed. In [vm-00282](../00282-crossing/README.md) the informed choice was perfect four frames into each board on a smaller catalogue, even during rule switches. Does an internal prediction of a few held frames improve raw output and feedback-based routing across display ages?

## One change to frozen inference

Keep the two vm-00279 snapshots and the choice based on the original 24 observed frames. Detect changes by exact equality of whole pixel images. If the last two complete intervals between observed changes agree and are at least four frames long, suppose the latest display will also last at least four frames. Append just enough repeats of the most recent image to complete four appearances, at most three, and discard the same number of earliest frames. Otherwise do nothing. The model sees only this 24-frame input. Count the repeated images as the first forecast steps. Read the remaining predictions from the beginning of the model's next eight so all targets stay at their original times. This procedure neither waits for a future frame nor supplies an age or task label.

Compare Raw, this Alignment, and a Fixed control that always appends three repeats. All three use the same original short comparison from vm-00279. No tuning, gradient updates, replay or access to the closed exam.

## Readings

1. The same 128 open A and D boards at all seven ages. Score letter and joint conflict accuracy at +7, including the age-zero subset and losses at other ages. Show accuracy at all eight horizons for the selected model.
2. All four open Discs recordings, unchanged +8 food and poison. Report how often each correction activates.
3. The four continuous boards of vm-00282, rapid short reversals, fixed draw zero, all seven ages. Issue forecasts every seven frames, with no resets after the opening. At each age separately deploy the last +7 winner, initialized by the original suffix choice. Under each policy both predictors receive the same correction, and that policy's own +7 pixel errors decide the following choice. Check the first-frame problem on an actual switch stream. Include informed results with the true upcoming action to distinguish a poor choice from a bad prediction.

Require Alignment to improve age-zero joint accuracy by at least 30 points over Raw, lose at most one point on the other ages together, hold Discs food within one point and reduce letter errors overall on the continuous draw. Report differences from Fixed and compare age three to the previous stream and the original open decisions to vm-00279. Check that no forecast was replaced by a later target. This is an intervention on one fixed cadence. Ill-timed changes and unreliable exact repeats require separate tests.
