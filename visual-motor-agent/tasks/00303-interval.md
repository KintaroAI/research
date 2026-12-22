# Task 00303 · How much history is enough to recognize the clock?

All regular-display errors of [vm-00286](../00286-events/README.md) were in histories too short to contain two complete intervals. Does using only the most recent complete interval work on new content, including when the clock is irregular?

## Comparison

Freeze both predictors and vision. Generate 64 fresh permutation boards with generator seed 303, disjoint from each other, the two source models' training boards and the standard 128 test boards under all compositions of spatial and substitution shifts. No closed exam inputs. Test A and D separately on every board and phase, using the same final image and time schedule in each pair. For each 24-frame history and eight-frame future, compare the following choices.

- Raw uses vm-00279's predictor choice and unmodified output.
- Two uses vm-00286's timing normalization and second imagined change, triggered by two consecutive complete equal intervals of at least four frames.
- One changes the trigger to the latest complete interval of at least four frames, including when an earlier interval disagrees. Rebuild the last four observed images as before. If only three are visible, repeat the earliest as the missing first input. The period and age are measured from pixels only. For both One and Two, if the current image has already lasted longer than inferred, cap the forecast phase at the last expected frame of that display. This extends Two to overdue histories where the previous test could otherwise request three changes. No trigger means Raw.

## Test schedule

Use fixed durations 4, 6, 8 and 10, none in the previous development sweep. Check every age, with no reset or duration label supplied. Also sample every age of the current display in two stress tests. Alternating uses durations 6 and 10 in turn, with each equally often the current interval. Jitter chooses each duration independently from 5, 7 and 9. Use eight blocks per board per stress test with fixed draw 303, paired across policies. These are single observations from histories of a constant action rule. Only the durations vary. For safety check that neither trigger fires on the four open Discs recordings and use the established frames for the unchanged fallback.

Count mean correct glyphs over both rules and all eight horizons, joint hits on +7 conflicts and choice accuracy, coverage, period errors and the subset where One has to repeat its oldest input. Separate timing mistakes (wrong number of expected changes) from incorrect outputs despite a correct predicted count. Check original and translated inputs against the two parent implementations, and compare all reachable deadlines independently. Preserve the closed exam.

Advance One on regular displays only if it gains at least five points in eight-horizon mean over Two at duration 10, loses at most one point on either score at each other regular duration, and reaches at least 95% joint at every regular duration. A loss over two points in mean relative to Two or Raw on either irregular schedule rules out a general replacement. Record gains and losses without retuning. Exact repeats, known training cadence, prior skills and small deterministic images remain strong assumptions.
