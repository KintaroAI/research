# Task 00449 · Can mild command sampling teach a better detour?

First evaluate the final frozen vm-00432 students Ramp and Mean with mild sampling using the matched vm-00433 grid. Then continue the Ramp student alone in two branches. No additional teachers, dream training or closed exam. Keep the preceding experiments intact.

## One change

Use temperature 0.01 on the five raw predicted command brightness scores, after the existing Explorer visit penalty during play. Use one recorded stream of uniform draws (seed 44901), transforming scores by softmax in the usual command order. This is milder than the fixed 0.03 and 0.05 in vm-00426. Greedy chooses the maximum as before. Mild samples every decision. Both learn from their own executed command with noisy lighting and the simulator’s real outcome.

## Frozen check

Hold weights fixed. Match starting boards, post-click histories and lighting to the greedy carry tests of vm-00433, both with and without the visit rule. Replay four sampling sequences per input, sharing draws across models and visit conditions. Report non-greedy actions, matched gains and losses, and success on familiar and reserved horizontal and vertical boards. This measures exploration at inference only. Repeated trials on a board are dependent.

## Training and transfer

Use the full vm-00432 Ramp state at 500k of practice plus 500k of play. Resume the actual world, recent frames, current attempt, visit history, optimizer moments, clock and moving teacher. Continue each branch for 100k more decisions with one dense Adam update per decision at 0.000003, teacher movement 0.0001 and disagreement weight 0.571546. Keep vision frozen. No replay. Attribute hits and timeouts to the interval where the attempt ends, including any attempt in progress at the fork. Verify initial equality and account for divergence after the first sampling change.

Evaluate the students without learning, sampling, teacher or visit penalty on the original tests at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k of additional play. Count the 180 empty two-target games, 360 obstacle boards, horizontal and vertical forced detours (72 each) and 36 paired layouts. At the end also retest the matched post-click grid without sampling, with and without visits. Compare against the starting checkpoint as well as against each other.

Our main question is whether Mild improves generalization after we remove sampling. Seek at least 12 additional unassisted vertical wins over Greedy at both 75k and 100k, with at most nine fewer two-target games and at most six fewer horizontal detours. Report smaller changes and sampled-only gains separately. Also report the number of commands that differed from greedy, the overall and final 10k live rates, and whether live success falls by five percentage points or more. This is a single paired continuation. The branches generate different future data. Verify commands, state continuity, learning, media and reproduction from the committed code.
