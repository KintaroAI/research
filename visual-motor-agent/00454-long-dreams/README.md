# 00454 · How many moves can one Transformer imagine?

**Complete · 2026-12-25.** Source `exp/vm-00454` · [Plan](../tasks/00469-long-dreams.md) · [Reproduce](Makefile)

**At 1M, all 32 imagined boards stayed correct on 67/288 legal walks and 107/288 routes with eight wall attempts. At 500k the counts were 29 and 2. With its own commands and imagined feedback the later model solved 278/288 mazes, including 252 with every preceding board correct.**

[Inspect the dreams](/home/user/data/research/visual-motor-agent/exp_00454/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00454/videos/forecast.mp4) · [Matched counts](/home/user/data/research/visual-motor-agent/exp_00454/eval/paired.json)

![Imagined boards compared with simulator outcomes](images/accuracy.png)

## Same moves for both models

We froze [500k](../00452-paired-moves/README.md) and [1M](../00453-wall-moves/README.md) from the same training run. Each started with the same 24 real frames on each of 288 open mazes. After that the only board pixels available to the predictor came from its own forecasts. The test asks how far a single mistake can be postponed. Every cursor, target and obstacle tile has to match the simulator at **every** step up to the stated length.

| Route | Training | Step 4 | Step 8 | Step 16 | Step 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk | 500k | 246 | 236 | 125 | 29 |
| Walk | 1M | 271 | 264 | 175 | 67 |
| Eight walls | 500k | 133 | 67 | 11 | 2 |
| Eight walls | 1M | 268 | 258 | 202 | 107 |

- **Walk** makes 32 legal moves. It follows a shortest path to the target, then walks on without clicking, favoring unvisited cells and avoiding immediate reversals when possible. Demonstrations always click on arrival. Walking *away* from the target therefore asks for behavior absent from the demonstrations.
- **Eight walls** makes 24 legal moves and eight attempts to enter an internal obstacle. We aimed for every fourth decision. For 31 of 288 mazes no legal path could do that exactly. Before inference we allowed the fewest possible one-step shifts. Of 2,304 contacts, 2,259 fell on schedule, 43 one move early and two one move late. Every attempt still hit a real obstacle. Both checkpoints received identical command lists and lamp textures for each script.

The routes differ between the two scripts. Comparing checkpoints within a script holds the commands fixed. Comparing the two scripts mixes collisions with different routes.

### Where the first error appeared

| Route | Training | Open exact | Wall exact | First error moving | First error at wall | No error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk | 500k | 4,881/9,216 | — | 259 | 0 | 29 |
| Walk | 1M | 6,498/9,216 | — | 221 | 0 | 67 |
| Eight walls | 500k | 1,663/6,912 | 309/2,304 | 85 | 201 | 2 |
| Eight walls | 1M | 5,511/6,912 | 1,773/2,304 | 143 | 38 | 107 |

“Open exact” and “Wall exact” score individual boards, including later steps after the first mistake. The first-error counts and the “No error” column sum to 288 on each row.

The first collision shows the biggest difference. Given correct boards up to the first attempt, the older model held the cursor in place on 133/248 routes. The later one did so on 268/269. It then drew the next legal move correctly on all 268. On the 236 shared starts still correct before this attempt, 108 changed from a failure to a success and none changed in the opposite direction.

| Event | 500k event | 500k next | 1M event | 1M next | Shared | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reach target | 220/231 | 162/220 | 259/265 | 229/259 | 218 | 11 | 6 |
| Wall 1 | 133/248 | 126/133 | 268/269 | 268/268 | 236 | 108 | 0 |
| Wall 2 | 67/115 | 62/67 | 258/259 | 257/258 | 105 | 47 | 0 |
| Wall 3 | 27/51 | 23/27 | 236/243 | 229/236 | 46 | 21 | 0 |
| Wall 4 | 11/19 | 11/11 | 202/211 | 195/202 | 16 | 7 | 0 |
| Wall 5 | 6/9 | 5/6 | 175/181 | 171/175 | 8 | 2 | 0 |
| Wall 6 | 3/5 | 3/3 | 144/151 | 143/144 | 4 | 0 | 0 |
| Wall 7 | 3/3 | 3/3 | 127/131 | 122/127 | 3 | 0 | 0 |
| Wall 8 | 2/3 | — | 107/110 | — | 3 | 1 | 0 |

This additional reading uses the saved images. An event is scored only if every preceding board was correct. The next step is scored only when the event was also correct and another decision remained. After a wall, that next command is always a legal move. “Shared” counts starts with correct histories in both checkpoints immediately before the event. Gains and losses compare event accuracy on just those starts. These denominators shrink over time and select easier histories.

### Can a later board be right again?

Only the board at the named step has to be right in this table. A model can regain the correct state after an earlier error.

| Route | Training | Step 4 | Step 8 | Step 16 | Step 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk | 500k | 252 | 244 | 140 | 48 |
| Walk | 1M | 283 | 277 | 195 | 128 |
| Eight walls | 500k | 141 | 81 | 19 | 5 |
| Eight walls | 1M | 279 | 271 | 226 | 165 |

The paired comparison below returns to **uninterrupted** accuracy. A gain means a start failed at 500k but stayed correct through this step at 1M. A loss means the reverse.

| Route | Step | Both | Gained | Lost | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk | 4 | 237 | 34 | 9 | 8 |
| Walk | 8 | 220 | 44 | 16 | 8 |
| Walk | 16 | 103 | 72 | 22 | 91 |
| Walk | 32 | 16 | 51 | 13 | 208 |
| Eight walls | 4 | 127 | 141 | 6 | 14 |
| Eight walls | 8 | 58 | 200 | 9 | 21 |
| Eight walls | 16 | 9 | 193 | 2 | 84 |
| Eight walls | 32 | 2 | 105 | 0 | 181 |

## What if the model also chooses the moves?

The brightest command light decides each move from the imagined history. The simulator executes the same commands out of view. A real successful click ends the trial. The random replacement board has no predictable answer. The model gets no signal about other outcomes.

| Training | Reached | Solved | Shortest | Clean solves | Stalls / scored | Any stall | Full 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 199 | 195 | 159 | 167 | 2,185/5,708 | 102 | 93 |
| 1M | 278 | 278 | 223 | 252 | 275/4,399 | 25 | 10 |

A clean solve requires every preceding board to be right. Stalls count blocked directions and clicks off target. A route can finish early after a mistake or remain perfectly accurate while making no progress.

| Training | Step | Clicked by step | Clean clicks | Perfect / active | At least half moved | No movement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 4 | 0 | 0 | 219/288 | 219/258 | 0/20 |
| 1M | 4 | 0 | 0 | 266/288 | 266/288 | — |
| 500k | 8 | 0 | 0 | 196/288 | 195/249 | 0/14 |
| 1M | 8 | 0 | 0 | 263/288 | 262/286 | — |
| 500k | 16 | 129 | 114 | 56/159 | 56/95 | 0/10 |
| 1M | 16 | 163 | 151 | 104/125 | 102/119 | — |
| 500k | 32 | 195 | 167 | 2/93 | 2/14 | 0/8 |
| 1M | 32 | 278 | 252 | 2/10 | 0/3 | — |

At each step, a maze either finished with a successful click or still has a scored board. The last two columns report perfect sequences within two subsets of the latter group. Each entry gives the number correct over the number eligible. “No movement” means the real cursor never moved up to that step. “At least half moved” means at least half of those decisions changed its position.

| Training | Open exact | Wall exact | Edge exact | Miss exact | First moving | First wall | First other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 3,041/3,523 | 27/1,530 | 5/461 | 0/194 | 48 | 71 | 0 |
| 1M | 4,001/4,124 | 77/137 | 4/42 | 0/96 | 33 | 1 | 0 |

The first four score columns count individual commands. The last three count trials by the first wrong board, including trials which subsequently clicked. Policies can choose different commands and visit different boards. These comparisons describe their behavior.

On [maze 16](/home/user/data/research/visual-motor-agent/exp_00454/comparison.html#free/16/32), the 1M model predicted every board correctly, moved just five times and timed out. The 500k model clicked in 12 decisions. The later model had only ten timeouts. Two stayed visually correct for 32 steps. Both of those moved on fewer than half their decisions. The better test of a long, active dream is the fixed walk. On that test the 1M checkpoint got all eight boards right on 91.7% of starts, all sixteen on 60.8%, and all thirty-two on 23.3%.

## How to reproduce it

The [prediction loop](../dev/longdream.py) draws each supplied command over the most recent board and calls the same frozen Transformer to predict the result. The command lights are restored on the returned pixels. We use the first image of each eight-image forecast. The history slides twice per movement, once for the supplied command and once for the predicted result. A fixed command needs one forecast. Choosing a command inside the dream requires another forecast. The final command can therefore depend on earlier visual errors. There is no search, learning, replay, coordinate correction, reset within a trial or closed exam.

Use `make test run OUT=/tmp/vm454-copy` here with the vm451 and vm453 archives. The [scorer](../dev/longdream_scores.py) replays each sequence in the simulator. The [independent check](../dev/longdream_verify.py) reconstructs both routes, the minimal shifts, all feedback histories and scores, and samples forward passes on CPU. The first four boards of the legal and self-chosen walks match vm453. The [event breakdown](../dev/longdream_contacts.py) was added after reading the 500k baseline. [Viewer code](../dev/longdream_media.py) · [Event counts](/home/user/data/research/visual-motor-agent/exp_00454/eval/contacts.json) · [Hashes](/home/user/data/research/visual-motor-agent/exp_00454/SHA256RESULT)

The interactive gallery includes 144 starts, 48 from each distance band. All counts use 288 starts. This is one seed on one open maze generator. Both training duration and exposure to walls changed between checkpoints. The ability to simulate actions and the ability to choose them are separate here. Nothing used the expected consequences to rank commands.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00454/tag-verification.log) passed 181 tests, the visual audits and CPU checks. It regenerated all 32-step evaluations from both sets of frozen weights. The predictions, scores, images, viewer and video matched byte for byte.

## Next

Try a frozen test where the model can reject a proposed direction if its own predicted board shows no movement. Compare it with the same greedy policy and count both escapes from walls and mistaken rejections of legal moves.
