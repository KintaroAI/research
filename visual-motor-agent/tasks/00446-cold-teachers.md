# Task 00446 · Can a teacher and student learn together from random weights?

Train four Transformers on the RTX 3090. All start from the same freshly drawn parameters (the repository’s random predictor seed 23301), zero Adam state and vm-00222 frozen shared vision. Each teacher starts as a copy of its student. Reuse the demonstrations from vm-00423, never its trained weights. The demonstration policy moves horizontally first, with a visible block off the route. Each student observes the same 100,000 decisions at learning rate 0.00003, then acts and learns for 100,000 decisions at 0.000003 with the usual Explorer visit rule, lighting and layout seeds 43702 and 43701. Keep weights, moving teachers, Adam moments and update clock through the switch. One update per decision. Open tests only, no replay or temperature.

| Run | Disagreement weight in both phases |
| --- | --- |
| Control | No teacher |
| Mean | Constant 0.571546 |
| Ramp | Linear from zero on the first demonstration to 0.571546 at update 20,000, then constant |
| Reward | 1 except 0.1 on each confirmed hit and the following three decisions, renewed on another hit |

The moving teachers follow the post-update student by 0.0001 per decision in both phases. Reward uses the actual successful clicks in the demonstration stream, then the agent’s own hits. The teacher only predicts from past frames. No teacher acts during play.

## Readings set before training

With learning, teacher and visit penalty off, check at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k within each phase. Check teachers separately at the end of practice and at 50k, 75k and 100k of play. Verify both sides of the switch. Count successes on 180 empty two-target games, 360 obstacle games, the 144 forced detours and 36 paired layouts requiring different first moves and two three-turn wins. Note the first checkpoint with at least 144 empty pairs and the end of practice. Compare learning speed and final retention separately. Check retention by layout against each student’s own practice results and acquisition on initially missed games.

Use the previous pilot’s late tests at both 75k and 100k of play. Seek at least 144 empty games for retention and 18 three-turn pairs for anticipation. For an unassisted advantage over another schedule require 18 extra obstacle wins, no fewer detours and at most nine fewer empty games at both ages. Seek a five percentage point gain in live success per resolved attempt. Compare each teacher student with Control, Ramp with Mean and Reward with Mean and Ramp. Report both directions where informative. Track collisions, wrong clicks, recovery, direction, teacher disagreement and realized penalty. One seed, same demonstration history, live histories can diverge. Compare against earlier pretrained results only as context. Audit the data, schedules, commands, student and teacher updates and reproduction from the tag. Store results and video in exp_00431.
