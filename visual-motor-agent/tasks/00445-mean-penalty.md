# Task 00445 · Does the timing of a weaker teacher penalty matter?

Run one new 100,000-decision student on the 3090, called Mean. Match vm-00429 Slow and Reward except for a constant teacher disagreement weight of 0.571546. Reward applied 0.1 on 47,606 updates and 1 on the other 52,394. Check this average from the archive before starting. Reuse Slow (constant 1), Reward (successful click and next three updates discounted) and Control (no teacher) from vm-00429. Do not repeat training them.

Start the student and moving teacher at the same vm-00423 practice checkpoint. Retain the student’s Adam state, frozen vision, learning rate 0.000003, moving average step 0.0001, action and visit rules, one update per decision and seeds 43701 / 43702. No training replay, sampling or movement trace. Use open tests only.

## Checks set before training

Compare Reward with Mean to test timing and Mean with Slow to test strength. Include Mean versus Control. Keep the vm-00429 effect sizes. Look for at least five percentage points higher live success over resolved attempts. For an unassisted advantage, require at least 18 extra obstacle wins out of 360 at both 75k and 100k, with no fewer forced detours out of 144 and at most nine fewer empty games out of 180. Score both directions for Reward and Mean. If neither clears the threshold, leave timing unresolved. Also check the absolute targets of 144 empty games and 18 of 36 three-turn pairs at both ages.

Read each student with no learning, teacher or visit penalty at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k. Test the moving teachers separately at 50k, 75k and 100k. Count retention of the original 46 obstacle wins, new layouts solved, detour directions, matched gains and losses, late stability, immediate clicks and opening bias. Check actual penalty exposure and disagreement. Equal mean coefficients can still give different gradient contributions and live histories. One seed is a pilot. Verify commands, boards, selected updates and reproduction from the tag. Keep data and video in exp_00430.
