# 00470 · Can we trust four imagined moves halfway through a maze?

**Complete · 2026-12-26.** Source `exp/vm-00470` · [Plan](../tasks/00485-midgame-dreams.md) · [Reproduce](Makefile)

**Use the frozen 12k teacher for the first learning pilot.** On 11,634 paths that began with a different move from the student's, it kept 11,147 and predicted every board correctly on 11,100. Five of its 216 accepted claims of reaching the target were false. The 60k teacher also passed the screen. It supplied 293 fewer correct paths, though it identified three more real arrivals among kept paths.

[Try the same four moves with both teachers](/home/user/data/research/visual-motor-agent/exp_00470/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00470/videos/forecast.mp4) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00470/summary.json)

![Proportion kept and correct through each of four movements](images/accuracy.png)

## Which paths survived?

The [previous test](../00469-dream-reliability/README.md) started at maze openings. Here the [60k student](../00468-double-queries/README.md) had already taken at least one action and received the real board back. We used all 3,878 active histories off the target with at least four decisions left, across 288 open mazes. Each history supplied 24 real frames. We tried all four initial directions, each followed by three uniformly sampled directions fixed in advance. This gave both frozen teachers the same 15,512 paths. The three alternatives at each decision are our main test. The fourth path shares only the choice of initial move by design.

We kept a path only if every imagined board showed one readable cursor and one readable goal. Correct means that the decoded cursor, goal and every wall matched the simulator at every step. The filter could see only the predicted pixels. In the table, wrong counts errors that survived the filter.

| First direction | Paths | Teacher | Kept | Correct and kept | Wrong and kept | Rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alternative | 11,634 | 12k | 11,147 | 11,100 | 47 | 487 |
| Alternative | 11,634 | 60k | 10,854 | 10,807 | 47 | 780 |
| Student's | 3,878 | 12k | 3,620 | 3,594 | 26 | 258 |
| Student's | 3,878 | 60k | 3,568 | 3,542 | 26 | 310 |
| All | 15,512 | 12k | 14,767 | 14,694 | 73 | 745 |
| All | 15,512 | 60k | 14,422 | 14,349 | 73 | 1,090 |

Among alternatives, both teachers kept 10,541 identical paths with every board right. The earlier teacher alone managed another 559, the later teacher alone 266. Only six of their 47 accepted errors overlapped. [An example that improves at 60k](/home/user/data/research/visual-motor-agent/exp_00470/comparison.html#3/2/L/2).

## Did the cursor really reach the target?

We checked each path's first apparent arrival against the simulator at that step. There were 292 alternative paths on which the real cursor reached the goal at least once. Movement continued for four steps even after reaching it. No branch clicked or received a reward.

| Teacher | Accepted claims | True | False | True share | Real arrivals on rejected paths | Real arrivals missed on kept paths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12k | 216 | 211 | 5 | 97.7% | 80 | 1 |
| 60k | 220 | 214 | 6 | 97.3% | 77 | 1 |

The 12k teacher retained 95.8% of alternative paths, yet the filter lost 80 of the 292 real arrivals. In 74 of those 80, the teacher had already correctly identified an arrival before the first unreadable frame. The corresponding count at 60k was 68 of 77. This suggests a specific cost to checking all four frames even after success. [Both teachers can still be fooled by a readable board](/home/user/data/research/visual-motor-agent/exp_00470/comparison.html#39/10/R/4). [Here they agree with the simulator](/home/user/data/research/visual-motor-agent/exp_00470/comparison.html#1/8/U/2).

Both teachers cleared the planned thresholds of 50% coverage, 95% completely correct among accepted paths and 95% true among accepted claims. This screen only justifies a small pilot. A path that reaches the goal may still be inefficient or tell the student something it already knows.

## What did we lose at walls?

These are individual board forecasts on the alternative paths. They can be right even when a different step is wrong. Admission uses all four frames. The first two rows are a subset of the next two.

| Movement | Teacher | Attempts | Correct | Correct discarded | Wrong discarded | Wrong kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Internal wall on first step | 12k | 3,101 | 3,093 | 97 | 8 | 0 |
| Internal wall on first step | 60k | 3,101 | 3,030 | 148 | 70 | 1 |
| Internal wall at any step | 12k | 10,615 | 10,398 | 198 | 201 | 16 |
| Internal wall at any step | 60k | 10,615 | 10,002 | 329 | 590 | 23 |
| Outer edge | 12k | 8,066 | 7,928 | 168 | 127 | 11 |
| Outer edge | 60k | 8,066 | 7,739 | 210 | 292 | 35 |
| Legal movement | 12k | 27,855 | 27,148 | 629 | 625 | 82 |
| Legal movement | 60k | 27,855 | 27,091 | 992 | 707 | 57 |

[Step through a correct wall stop thrown away after the cursor fades](/home/user/data/research/visual-motor-agent/exp_00470/comparison.html#2/3/D/4). The viewer includes 96 selected histories. Its aggregate counts cover all 3,878.

## Reproduction and limits

[Inference](../dev/midream.py) uses the [12k teacher](../00464-maze-teacher/README.md) and 60k teacher with frozen [vision](../00451-paired-vision-tuning/README.md). At each step we issued the chosen command using the current lamp texture, took the first predicted result and restored only its command strip. We logged all four forecasts even on rejected paths. Simulator results entered [scoring](../dev/midream_scores.py) after prediction. For the extra timing check above, count rejected alternatives with a correct first apparent arrival strictly before the first unreadable board. The [independent CPU check](../dev/midream_verify.py) rebuilt the histories, inputs and scores. All 96 sampled forecasts were within one gray level of their GPU versions.

These histories overlap and the two teachers share training history. This is one student's path through the open set. The test does not establish performance on unfamiliar layouts, long dreams, successful clicks or student learning. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm470-copy` with vm451, vm464 and vm468 available. [Settings](/home/user/data/research/visual-motor-agent/exp_00470/config.json) · [Viewer code](../dev/midream_media.py) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00470/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00470/tag-verification.log) passed 177 tests, the media tests and independent CPU checks. It repeated all four-move branches from all 3,878 histories for both teachers. Predictions, scores, viewer, figure and video matched byte for byte.

## Next

Use the frozen 12k teacher on separate training histories. Test whether adding the first move of a short, readable path to a target helps the student find shorter routes on the open mazes. Keep real outcomes as the source of world supervision. Test the student on its own with learning off.
