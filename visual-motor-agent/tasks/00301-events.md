# Task 00301 · Translate the input and output clock together

[Task 00299](00299-midpoint.md) found good forecasts at seven frames per display, but its timing correction did not transfer. The five-frame clock sometimes needs two changes in the same forecast. The nine-frame clock sometimes needs none. Can we use the frozen predictors for one change at a time, then put the predicted images on the inferred real clock?

## One representation

Use exactly the task 00299 inputs and frozen models. Recover the four most recent displayed images when the last two complete intervals are equal and at least four frames each. The information is in the 24 observed frames. Express those four images using the familiar clock, showing each one for 6, 7, 7 and 4 frames respectively. This gives a 24-frame context. Score the two models on the observed suffix of this representation, retaining the same error rule. The candidate next image is each model's +7 forecast. No change before the next expected boundary. After that boundary emit the candidate, until a second change is due. To predict the second change, feed that model its own rounded candidate as the latest of four images. Keep the same model during this imagined continuation.

Without enough timing evidence the two models, selector and eight predictions all use Raw. The only timing signal comes from exact pixel equality inside the observed history. No expert labels, waits or updates. The seven-frame normalization deliberately uses knowledge of the original training cadence. Temporal translation here requires alternating sharp, stationary images.

## Controls and decision

Use Hold (stop at the first predicted image), Events (also predict the second change) and OriginalChoice (as Events, using the raw suffix comparison). Compare to Raw and Combined from task 00299. Keep the seven-frame open set, faster five-frame and slower nine-frame durations, four motion recordings and the rapid short switching draw 1 with all seven ages. Use independent first choices and subsequent +7 feedback for each method on the continuous stream. Test every horizon, including two-change targets separately. Record the number of branches actually used. Keep the closed exam unopened.

Require Events to gain at least five percentage points on mean glyph accuracy across both rules and all eight horizons over Raw on **both** novel clocks and lose no more than one point of joint conflict accuracy at +7 on either. Also require at least 95% joint on seven-frame displays, food within a point and no increase over Raw in stream misses. For the specific claim of making two changes, require at least 75% joint on the 3,810 two-change conflicts on the fast clock. Check the gain over Hold and report the gap when the comparison stays on raw frames. This is a follow-up on the same development data. A win deserves fresh boards and unfamiliar timing.
