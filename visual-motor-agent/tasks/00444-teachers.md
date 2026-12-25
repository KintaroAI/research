# Task 00444 · Can a second predictor protect Explorer without replay?

Run one 100,000-decision continuation for each of three teachers. Start both predictors at the end of vm-00423’s 100,000 demonstrations with visible obstacles. Reuse its Explorer as the no-teacher comparison. The new models train on one RTX 3090. Explorer originally trained on a 4090. Compare all on the same 3090 tests and verify matching initial forecasts. Use the same inherited Adam moments and clock, frozen vision, game, layout and light seeds, familiarity penalty, greedy selection and rate 0.000003. Only the student selects commands. No replay of experience, teacher actions, obstacle labels, distance hints, temperature or movement trace. Open tests only.

On the actual preceding 24 frames, the teacher and student each forecast the next eight. Keep the original student objective of latent and decoded pixel mean squared errors against the executed command and real outcomes. Add a weighted sum of the same two errors against the detached teacher forecast. One backpropagation and one dense update per decision. The teacher never sees the outcome before predicting.

- Frozen keeps the starting teacher and a penalty weight of 1.
- Slow uses the same penalty. After each update, move the teacher 0.0001 of the way toward the updated student (half-life about 6,931 decisions).
- Reward uses the same moving teacher. After the world confirms a successful click, reduce the penalty from 1 to 0.1 for that update and the following three. A new hit renews the window. No stacking. The learning rate remains fixed.

## Checks fixed before training

Use the vm-00428 comparisons. Seek five percentage points more successful clicks per resolved attempt than Explorer. Test the student without learning, teacher, or familiarity at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k. At both 75k and 100k require 18 more obstacle wins out of 360, no loss of forced detours out of 144 and at most nine fewer empty games out of 180 than Explorer. Check the absolute goals of 144 empty games and 18 three-turn pairs out of 36 at both ages. Compare Slow with Frozen and Reward with Slow. Count matched routes gained or lost, direction, retention, click opportunities and directional first-move bias. Report live halves and last 10k, collisions, recovery, wrong clicks and timeouts.

Track teacher disagreement and reward windows. Check matching starts, actions, learning signals and selected optimizer and teacher updates. Verify the forecasts and regenerated results from the tag. One seed, different live paths after actions diverge. The archived control also differs in training hardware.

## Matched control added by request after the 25k check

The three 3090 students matched each other after their first update. The 4090 archive differed by up to 1.19 × 10⁻⁷ per weight despite identical starting test results. The owner authorized repeating the original no-teacher Explorer on the same 3090 with the original seeds, optimizer and settings for 100k decisions. Apply the same criteria and checks above to this Control as the main comparison. Retain the 4090 comparison and quantify the gap between the two controls separately. As a supplemental analysis, count retention of the 46 initially solved obstacle layouts and acquisition on the other 314 at 50k, 75k and 100k.
