# Task 00314 · Can an old prediction help identify a new skill?

The wide A cluster could absorb D in [task 00305](00305-spread.md) when A came first. The original vm-00241 predictor can already shift letters and track motion. A prediction check can distinguish histories that look similar but follow different rules. Use the unchanged starting predictor as a common probe, even after a writer has been assigned. This differs from asking each changing predictor to judge its own surprise in task 00308.

## Freeze the expectations

Reuse the two phases, six initial block orders, final D return, and 24-frame visual keys of task 00305. Require the same 1,632 histories for each phase. For the same initial 24 observations, forecast the last eight from the first 16 using vm-00241 at 960k with frozen vm-00222 vision. Compare the latent plus pixel mean squared error with the error of predicting a repeat of the last visible four-frame latent clip twice, decoded the same way.

Test one additional yes/no observation per key. **Relative** marks the history unfamiliar if the predictor fails to beat that repeat. **Absolute** marks it unfamiliar if the predictor's error exceeds 0.125. This second method is a development control. We selected this threshold after seeing the gap between A (at most 0.097) and D (at least 0.154) on the original open histories, so it cannot count as independent evidence of generalization. **Visual** ignores both marks.

## Give compatible slots priority

Begin with three empty slots. For each new history, consider the occupied slots whose majority mark matches the current mark. Store just a count of unfamiliar histories along with each key sum and total count. Break a tied majority in favor of familiar. If the best compatible cosine is below 0.50 or there is no compatible slot, take the first unused slot when possible. With all slots occupied, prefer the best compatible one if any, otherwise the best visual match. Keep the previous writer if eligible and within 0.05 of that best match. Count the chosen mark and update the key sum after assignment. Visual considers every occupied slot compatible. Do not use world labels, visit starts or future frames. The initial episode boundary is known.

## Decision

Score by the same best single one-to-one mapping and final open visual classification test as task 00305, applied to each arm with its own compatibility check and no previous writer on open histories. For a pass require 99% correct assignments, at most two consecutive errors and at least 95% of open histories for each world assigned correctly at the end. Report first recruitment, wrong episodes per visit, longest streaks, within-visit changes, unfamiliar fractions and final open assignments. Count passes across all 12 conditions for each arm. Advance Relative to training if it passes all 12 and improves the pass count over Visual. Report Absolute separately as a control even if the primary fails. Verify all key and probe inputs, decisions, counts and openings independently. These tests share the same trajectories across orders. No weight updates or closed exam.
