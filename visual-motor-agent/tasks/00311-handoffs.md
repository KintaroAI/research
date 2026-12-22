# Task 00311 · Can mature visual keys follow hidden switches?

Before training without an episode boundary, measure which examples each context would receive. Use the final sums from Guard in [task 00306](00306-writers.md). They only depend on the input stream, so the assignments and sums can be reproduced before the learning run ends. Verify them against Guard. Freeze these keys and the original vm-00222 encoder. No recruitment, prediction, key changes, gradient updates or labels at deployment. The mapping fixed in training is D, Discs, A in that order.

## Test streams and policies

Generate eight fresh board orbits disjoint from the main training and open letter boards. Hold each board for seven frames, moving to the next board by A or D. Keep the board itself continuous through a switch. Use 512 actions for each of three streams per board. Constant keeps the first rule, Stable changes after 48–80 actions and Rapid after 8–16, drawn independently and uniformly within each range. Truncate the last run. Balance the initial rule, cut into the initial display at a random age and give the router no indication of age or change. Define the first frame produced by the new action as the onset. The initial partial display inherits the first rule for scoring.

At the end of the 24 visible frames of each complete 32-frame example, decide where to send the eventual update. Use the last 24 images, never the next eight, to compute the usual adjacent-clip key. Compare nearest cosine, **Guard** with its 0.05 preference for the previous choice, and holding the first choice forever. No reset between decisions. Compare with a signalled Guard control that discards examples spanning a switch and starts afresh after 24 clean observations. Keep the Discs slot as a real competitor.

## Decision

Report each rule's routing accuracy on windows in which all 32 frame labels agree. Count every mixed window separately, by destination and position relative to the switch. Report false changes on constant streams. For each switch measure the time from first changed frame to the first of eight consecutive correct decisions, including the first decision at delay zero. Stop counting at the next switch or the last decision. Include unresolved and short final runs in the denominator. Report how many start within 31 frames and within 100.

Advance Guard as a reuse mechanism only if at each pace, including constant where applicable, both rules reach 99% pure-window accuracy, the longest consecutive run of incorrect pure decisions is at most eight, and at least 95% of switches start eight correct decisions within 31 frames. Report individual boards. Accuracy of routing alone cannot establish retention or safety of the mixed examples. Confirm pixel histories, key scores, decisions and metrics independently. Preserve the closed exam.
