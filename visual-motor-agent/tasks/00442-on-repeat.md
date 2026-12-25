# Task 00442 · Sample only after a repeated board

Repeat vm-00426 with one new 100,000-decision run, Repeat. Start at the very same vm-00423 practice predictor and Adam state with frozen shared vision. The deterministic Trace control is from vm-00425 and Adaptive from vm-00426. One training seed. Use the same layout and light generators, model, fading familiarity penalty, movement gradient trace, real outcome and execution feedback. No replay, teacher, new world, obstacle labels or distance hints. Use only open questions.

For the first decision of an attempt and after an unfamiliar result take the highest familiarity-adjusted score. If the preceding action returned to a board already seen during this attempt, sample from those adjusted scores at 0.05. Apply this rule again each turn. Clear at success and timeout. Keep seed 44101 aligned by decision number even when a turn is greedy. Learn once from every executed move as in Trace.

## Checks fixed before training

- Compare with Trace as in vm-00426. Seek five percentage points more successful clicks per resolved attempt over the full run. Report the first and second 50k and last 10k separately. Compare with Adaptive on the same measures. The same seeds allow different later games once actions diverge.
- With learning, familiarity and sampling off, evaluate at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k. Require at least 18 more obstacle wins than Trace out of 360, no loss of forced detours out of 144 and at most nine fewer empty games out of 180, at both 75k and 100k. Check the earlier targets of 18/36 three-turn pairs and 144/180 empty games at both ages. Compare the same layouts with Adaptive. Count the detours retained over the last three checks and direction of success.
- Separate turns eligible for sampling, actual changes from greedy, immediate repeats after collisions, successes with sampled movements, missed clicks and getting to the target. Verify every draw and boundary, check selected updates and reproduce evaluations and media from the tagged source.
