# Task 00292 · Can one controller adjust its waiting time?

The owner authorized continuing the research overnight through 08:00 Chicago time on 2026-12-22. Start from the proposal in [vm-00276](../00276-draws/README.md). Keep the two trained predictors frozen. Test the controller on a single stream of R and N with no announcement, reset or task ID at the boundaries.

## Test

Each of 128 paired draws uses the 3,072 open R/N examples at the final checkpoint exactly once. Preserve both orders of each pair. Shuffle pairs within each rule. Each period contains 768 observations and alternates between R and N either twice or 24 times, counting the first switch from the previous N. Alternate four periods, with each order first on 64 draws. Place the same number of misleading bursts per period, 12 doubles and 12 triples, inside stable stretches and at least eight examples from the nearest change. Vary positions and cues. Compare prediction errors against the shown outcome and score the true +7 letters. Use the opposite example's observed costs on corruption only after checking that histories, forecasts, durations, targets and winner signs match. Repeat the previous calibration procedure with fresh 75% reliable visual cues. Do not change any predictor weights, assign any training or open the closed exam.

Track a separate four-win decision for the same opening. After the second consecutive challenger win, count whether both of the next two comparisons also support that challenger, even if the main controller has already switched. Record one result per attempt only after both comparisons. Start with no positive evidence. When three or more of the last eight completed attempts persisted, allow the visual two-win shortcut. Otherwise require four. Choose the mode before the first win of each streak and hold it for that streak. Use a separate bit for cue support. Update after predicting. No privileged signal reaches this policy.

Compare Adaptive with Four, visually supported Two and Three, the same Adaptive with the cues shuffled in time, and a diagnostic that knows the period and selects Four or Two. Also measure fixed one-, two- and three-win rules without visual support. The diagnostic supplies a reference for the size of the opportunity. It cannot be used for deployment.

## Decision

Advance if Adaptive beats every fixed rule on mean total letter errors and frames on the wrong path, beats the shuffled control, and wins on at least 75% of the paired draws against the fixed rule with the lowest mean letter errors. Check separately by period order. Measure the cost of adapting in each direction, per-period delay, false switches, gate use, recovery and share of the diagnostic saving captured. Treat 100 frames as a timing reference only. Stop if a policy sees the schedule or future outcomes, if pairing fails, or if an independent reconstruction disagrees. Interpret solely as routing on one learned predictor pair. Select the next test from these findings.
