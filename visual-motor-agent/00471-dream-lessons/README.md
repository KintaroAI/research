# 00471 · Can dreams teach the student to take shorter routes?

**Complete · 2026-12-26.** Source `exp/vm-00471` · [Plan](../tasks/00486-dream-lessons.md) · [Reproduce](Makefile)

**Dream lessons produced six more shortest finishes, but the student lost ground on wall prediction.** Both students solved all 288 open mazes. With dreams the student took a shortest route on 248 instead of 242 and stalled six times instead of eleven. It also took 15 more decisions in total and predicted 18 fewer wall contacts correctly. This missed the planned requirement to preserve wall prediction.

[Compare the routes and the training examples](/home/user/data/research/visual-motor-agent/exp_00471/comparison.html) · [Watch the lessons](/home/user/data/research/visual-motor-agent/exp_00471/videos/forecast.mp4) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00471/summary.json)

![Frozen students after 12,000 more decisions and the quality of the extra command targets](images/accuracy.png)

## What changed when the student played alone?

Each frozen student played greedily with real board feedback. No teacher, search, sampling or learning was available in this test. The comparison is against the ordinary continuation at the same age. Every student solved every maze, so route length was the primary way to measure improvement.

| Student | Solved | Shortest | Stalls | Decisions | Correct next boards in play | Correct inserted wall outcomes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared 12k | 288 | 242 | 18 | 4,422 | 4,131 / 4,134 | 342 / 387 |
| Ordinary 24k | 288 | 242 | 11 | 4,383 | 4,089 / 4,095 | 274 / 387 |
| Dreams 24k | 288 | 248 | 6 | 4,398 | 4,107 / 4,110 | 256 / 387 |

With dreams, 14 mazes [gained a shortest finish](/home/user/data/research/visual-motor-agent/exp_00471/comparison.html#test/39/3) and eight [lost one](/home/user/data/research/visual-motor-agent/exp_00471/comparison.html#test/3/1). The students tied on the shortest route in 234 and both took detours on 32. Comparing their actual click times explains why the total went up. The dream student saved 41 decisions across 15 mazes but spent 56 extra across 15 others. A stall is a blocked move or missed click. Moving around a longer loop can avoid stalls and still waste time.

The board columns test different skills. In play we exclude the unpredictable scene after the click. Separately we force all five commands on each starting board. Both 24k students predicted **1,243 of 1,440** forced outcomes correctly. The dream student gained two correct movements, 14 outer-edge stops and two missed clicks, offset by 18 fewer internal wall stops. Among wall attempts it gained 20 and lost 38. Both students fell well below the 12k starting point on walls. The screen called for at least three extra shortest finishes with no loss in solves or correct wall forecasts.

## Were the extra commands good advice?

There were 10,444 eligible moments, 41,776 imagined paths and 714 lessons. **All 714 selected paths really reached the goal at the predicted step** when checked later in the simulator. That alone made a poor test of advice. The student was already choosing an optimal first movement on 712 of those 714 occasions. A first movement is optimal when it reduces the true shortest distance by one.

| How the lesson compared with the student's move | Lessons |
| --- | ---: |
| Repeated the same optimal move | 665 |
| Offered a different, equally good move | 35 |
| Replaced a suboptimal move in the training target with an optimal one | 2 |
| Favored a detour over an optimal move | 12 |

[At decision 16,936](/home/user/data/research/visual-motor-agent/exp_00471/comparison.html#lesson/16936/U/1) the student went left and the dream correctly suggested going up to reach the goal immediately. [At decision 12,302](/home/user/data/research/visual-motor-agent/exp_00471/comparison.html#lesson/12302/R/4) the student's downward move was better. The dreamed route went right and took four moves to reach a target two moves away. Each first direction got just one random continuation. The shortest route in that sample can start with a worse move.

The [distance check](/home/user/data/research/visual-motor-agent/exp_00471/logs/distance.log) uses true distance only after training. Of the student's 223 suboptimal decisions at eligible moments, 204 occurred farther than four moves away. Both useful corrections happened one move away. The seven harmful targets at that distance all pointed along three-move routes. In each case the direct branch already showed a correct arrival on its first board, then lost the cursor or showed multiple cursors later. Requiring four readable frames discarded the direct route.

| True moves left | Eligible | Student suboptimal | Lessons | Better first move | Worse first move |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 763 | 2 | 497 | 2 | 7 |
| 2 | 764 | 1 | 149 | 0 | 5 |
| 3 | 768 | 6 | 54 | 0 | 0 |
| 4 | 776 | 10 | 14 | 0 | 0 |
| 5 or more | 7,373 | 204 | 0 | 0 | 0 |

The student always executed its own command. These counts describe extra targets. They cannot tell us which lessons changed later behavior or explain the six extra shortest finishes by themselves.

## During live training

Over decisions 12,001–24,000, ordinary training produced 758 clicks, 662 shortest finishes, eight timeouts and 24 stalls. With lessons the counts were 762, 681, eight and 14. The faster stream encountered additional mazes. On the 766 games both finished, including the remainder of game 756, both solved 758. The dream student gained 40 shortest finishes and lost 25, for 677 versus 662. It used 11,934 decisions versus 11,984 on those games. The live comparison and frozen test measured different layouts at different stages of learning.

## How a dream became a lesson

The [12k student](../00464-maze-teacher/README.md) resumed in maze 756 after 12 moves, carrying the same Adam state and moving teacher. We compared with the [ordinary continuation](../00465-long-mentor/README.md) at decision 24,000. Both used the same sequence of training mazes and lamp textures by maze and move, the same frozen [vision](../00451-paired-vision-tuning/README.md), a learning rate of 0.00003 and one update per decision. The student's brightest command square determined its actual move. Its regular teacher followed its weights at 0.0001 per update.

We also kept a separate copy of the 12k teacher frozen for imagination. The [mid-game check](../00470-midgame-dreams/README.md) suggested it could forecast short alternative paths accurately. This time the histories came from the student's ongoing training games. No open evaluation history supplied a lesson.

1. Once a game was underway, with the cursor off the goal and at least four decisions left, take the last 24 real frames before the current command. Try each initial direction with three pre-drawn random movements. Reuse the current lamp texture and feed back the first predicted result with only the command strip restored.
2. Require four readable boards. Up to first arrival require unchanged walls and goal and no repeated cursor position. Choose the earliest arrival among these four sampled paths. Break ties in Up, Down, Left, Right order. This search can miss an available shortcut.
3. Add the winning first move to the usual objective even if the student already chose it. On the current pre-command image prediction, compare all five 8 × 8 squares with that command pattern. The extra term is 4/22 of their summed normalized squared error divided by 4,096. This gives each lamp pixel the weight of a first-frame pixel in a full real pair. A decision with no qualifying path gets the ordinary update.
4. Keep the student's actual action and the real resulting board in the normal stream. Imagined boards supply no pixel or latent targets. A single combined gradient advances Adam and the moving teacher once. The [implementation](../dev/dreamlesson.py) never uses simulator rollouts or true distances to choose a lesson.

## Verification and limits

[Scoring](../dev/dreamlesson_scores.py) uses the simulator after training to check proposed paths. The [distance breakdown](../dev/dreamlesson_distance.py) is a separate descriptive check. From `dev`, run `python dreamlesson_distance.py --out /home/user/data/research/visual-motor-agent/exp_00471` for those counts. Run `make test run OUT=/tmp/vm471-copy` from this experiment with vm451, vm452, vm453, vm463, vm464 and vm465 available. [Configuration](/home/user/data/research/visual-motor-agent/exp_00471/config.json) · [Viewer code](../dev/dreamlesson_media.py) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00471/SHA256RESULT)

The two live histories can diverge as soon as a learned change affects a command. This is one continuation on a familiar open benchmark. The target detector and lamp objective are specific to this game. This test does not isolate the effects of extra command practice, the search procedure and the reliability of the frozen teacher. The closed exam stayed sealed.

[Independent checks](../dev/dreamlesson_verify.py) reconstructed every live history, dream input, selection and score in the main comparison. All 80 sampled dream forecasts and 142 sampled frozen forecasts matched within one gray level. [Replaying the first and last 500 updates](../dev/dreamlesson_replay.py) reproduced predictions, loss terms, Adam and moving teacher exactly, including 30 and 35 lessons respectively. The gallery shows 128 selected training histories and all 288 mazes. The direct-branch check above reads the student's opening direction on the seven one-move detours in the stored dream pixels.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00471/tag-verification.log) passed 173 tests, the media tests and independent CPU checks. It repeated all 12,000 updates and the frozen evaluation. Weights, dreams, actions, scores, viewer, figure and video matched byte for byte.

## Next

First check the saved branches again with the filter stopping at the first apparent arrival. Count false arrivals and better versus worse advice before training again. That can address the seven discarded direct routes. The larger limitation is distance. To reach the decisions where most errors occurred, test a way to rank partial progress on a four-move path without requiring arrival. Keep forced wall forecasts in the comparison.
