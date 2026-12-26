# 00469 · How far can the student and teacher dream as learning continues?

**Complete · 2026-12-26.** Source `exp/vm-00469` · [Plan](../tasks/00484-dream-reliability.md) · [Reproduce](Makefile)

**The 60k teacher could imagine its own route to a successful click on all 288 open mazes, with every preceding board correct. Its accuracy on supplied random directions declined.** On identical random commands it drew all 32 boards correctly on 214 mazes at 12k and 132 at 60k. Even the first random move fell from 276 correct boards to 251. The first eight self-chosen moves improved from 285 intact dreams to 288.

[Inspect the dreams](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00469/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00469/summary.json) · [Click and agreement checks](/home/user/data/research/visual-motor-agent/exp_00469/signals.json)

![Progress over 60,000 decisions and exact imagined paths for the final pair](images/accuracy.png)

## How much of a dream can we trust?

The counts below require **every board correct from the first move through the indicated step**. Each fixed route has 288 starts. For self-chosen commands we show the intact count over the number still eligible. The last column gives the longest tested horizon meeting our 90% guide while all 288 starts are eligible. We use the guide to compare routes, without claiming a safe length for arbitrary dreams.

| Model and route | 1 | 2 | 4 | 8 | 16 | 32 | 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Student · Legal walk | 287 | 287 | 285 | 285 | 217 | 121 | 8 |
| Student · Eight walls | 287 | 286 | 275 | 256 | 203 | 131 | 4 |
| Student · Retrace | 287 | 287 | 285 | 285 | 256 | 242 | 8 |
| Student · Random | 249 | 239 | 225 | 204 | 170 | 114 | — |
| Student · Own moves | 287 / 288 | 286 / 288 | 286 / 288 | 286 / 288 | 112 / 113 | 3 / 4 | 8 |
| Teacher · Legal walk | 288 | 288 | 287 | 287 | 229 | 144 | 8 |
| Teacher · Eight walls | 288 | 286 | 277 | 259 | 220 | 162 | 4 |
| Teacher · Retrace | 288 | 288 | 287 | 287 | 272 | 266 | 32 |
| Teacher · Random | 251 | 242 | 228 | 216 | 183 | 132 | — |
| Teacher · Own moves | 288 / 288 | 288 / 288 | 288 / 288 | 288 / 288 | 104 / 104 | — | 8 |

The 60k teacher finished all 288 games by decision 27. By decision 16 it had already clicked 184 targets. The other 104 games were all still accurate through that decision. The dash at 32 means no games remained. Three of the student's four timeouts had every board correct. Accurate simulation can coexist with ineffective actions.

The 32-step retrace repeats a familiar eight-move route in both directions. The legal walk continues past the target and visits other cells. The teacher kept all 32 boards right on 266 retraces versus 144 legal walks. The first eight commands are identical. The contrast suggests that the route matters even at a fixed dream length.

**Errors can disappear later.** The teacher drew the last board correctly on 186 random walks but got the whole sequence right on 132. The student scored 167 versus 114. The [scores](/home/user/data/research/visual-motor-agent/exp_00469/summary.json) give both readings for all six horizons.

## What changed with continued learning?

Each group shows intact dreams through **8 / 16 / 32** decisions out of 288. All free games remained eligible through eight decisions. The original is the shared checkpoint after one million training decisions and before self-play. The remaining ages count live decisions.

| Snapshot | Legal walk | Eight walls | Retrace | Random | Own at 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 264 / 175 / 67 | 258 / 202 / 107 | 264 / 213 / 169 | 245 / 214 / 164 | 263 |
| Student 12k | 281 / 223 / 118 | 253 / 206 / 133 | 281 / 258 / 249 | 230 / 204 / 150 | 285 |
| Teacher 12k | 285 / 216 / 138 | 274 / 235 / 164 | 285 / 258 / 240 | 265 / 250 / 214 | 285 |
| Student 24k | 286 / 214 / 111 | 239 / 198 / 121 | 286 / 252 / 234 | 212 / 179 / 116 | 286 |
| Teacher 24k | 287 / 229 / 163 | 275 / 243 / 186 | 287 / 275 / 265 | 256 / 246 / 208 | 287 |
| Student 36k | 284 / 209 / 114 | 246 / 206 / 133 | 284 / 265 / 255 | 197 / 162 / 113 | 283 |
| Teacher 36k | 288 / 232 / 166 | 265 / 238 / 179 | 288 / 274 / 266 | 228 / 214 / 180 | 287 |
| Student 48k | 285 / 222 / 129 | 247 / 193 / 135 | 285 / 267 / 257 | 198 / 160 / 112 | 282 |
| Teacher 48k | 288 / 233 / 151 | 266 / 232 / 167 | 288 / 274 / 264 | 222 / 196 / 148 | 288 |
| Student 60k | 285 / 217 / 121 | 256 / 203 / 131 | 285 / 256 / 242 | 204 / 170 / 114 | 286 |
| Teacher 60k | 287 / 229 / 144 | 259 / 220 / 162 | 287 / 272 / 266 | 216 / 183 / 132 | 288 |

The 12k teacher was the strongest model here for random directions. Its 32-step score fell at every later checkpoint. Relative to 12k it lost 103 previously intact random routes and gained 21 by 60k. The student lost 75 and gained 39. Both finished below the original predictor's 164. The decline was selective. For the teacher the corresponding changes were 138 to 144 on the legal walk, 164 to 162 on the wall route and 240 to 266 on the retrace.

**Wall contacts accounted for most of the new first errors on random routes.** At 12k the teacher first went wrong on 29 internal walls, six outer edges and 39 legal movements. At 60k those counts were 100, 23 and 33. First errors are counted once per route. The student at 60k first failed on 104 internal walls, 21 outer edges and 49 movements.

The difference already appeared on step one, before any error could accumulate. For the same 94 random openings into internal walls, the teacher fell from 88 correct to 64. For the 143 legal openings it went from 139 to 140. On its own chosen paths at 60k the teacher attempted only one internal wall in 4,057 scored decisions. The forced eight-wall script first approached a wall around step four, after starting on a legal route. These tests sample different situations.

## Did the clicks in the dream actually succeed?

A hit means the simulator accepted a click. A clean hit requires all preceding boards to be exactly right. A stall is a blocked move or a missed click. The stall column counts games with at least one stall. Clicks include repeated attempts. A false claim is an issued click where the imagined cursor and goal were together just before the click but the actual cursor was elsewhere. The last column counts each maze at most once, checking only its first apparent success.

| Snapshot | Hits | Clean hits | Shortest | Timeouts | Any stall | Clicks | False claims | Mazes with false first claim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 278 | 252 | 223 | 10 | 25 | 374 | 82 | 9 |
| Student 12k | 286 | 283 | 242 | 2 | 10 | 288 | 2 | 2 |
| Teacher 12k | 287 | 282 | 249 | 1 | 8 | 287 | 0 | 0 |
| Student 24k | 286 | 284 | 245 | 2 | 7 | 307 | 16 | 2 |
| Teacher 24k | 288 | 286 | 253 | 0 | 4 | 288 | 0 | 0 |
| Student 36k | 283 | 279 | 241 | 5 | 6 | 327 | 38 | 2 |
| Teacher 36k | 287 | 286 | 256 | 1 | 4 | 308 | 21 | 1 |
| Student 48k | 285 | 281 | 250 | 3 | 7 | 293 | 1 | 1 |
| Teacher 48k | 288 | 288 | 257 | 0 | 1 | 288 | 0 | 0 |
| Student 60k | 284 | 283 | 256 | 4 | 1 | 297 | 13 | 1 |
| Teacher 60k | 288 | 288 | 262 | 0 | 1 | 288 | 0 | 0 |

The teacher at 60k made 288 clicks. All 288 looked successful and all succeeded. The student made 297 apparently successful clicks. Of those 284 succeeded. The other 13 came from [one maze](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html#free/60k/281/20). The student's first predicted result board had no readable cursor. By move 20 it imagined the cursor on the target at the top left. The real cursor was four cells below it. It kept clicking until timeout. Counting only the first apparent success per maze gives 284 real hits out of 285 claims. The teacher took a different route and clicked successfully on move 20.

## Could the model flag unreliable dreams?

We checked two signals after recording the forecasts. Each uses only the imagined boards to decide which sequences to keep. The first requires one readable cursor and one readable goal at every step. The second additionally requires the student and teacher to agree on every tile at every step, given the same sequence of commands. Neither method corrected an image. Each entry is **intact sequences / sequences kept** out of 288 starts for the 60k pair.

| Route and steps | Readable student | Readable teacher | Both agree |
| --- | ---: | ---: | ---: |
| Legal walk · 1 | 287 / 287 | 288 / 288 | 287 / 287 |
| Legal walk · 4 | 285 / 285 | 287 / 287 | 285 / 285 |
| Legal walk · 8 | 285 / 285 | 287 / 287 | 285 / 285 |
| Eight walls · 1 | 287 / 287 | 288 / 288 | 287 / 287 |
| Eight walls · 4 | 275 / 276 | 277 / 278 | 270 / 270 |
| Eight walls · 8 | 256 / 258 | 259 / 261 | 243 / 243 |
| Retrace · 1 | 287 / 287 | 288 / 288 | 287 / 287 |
| Retrace · 4 | 285 / 285 | 287 / 287 | 285 / 285 |
| Retrace · 8 | 285 / 285 | 287 / 287 | 285 / 285 |
| Random · 1 | 249 / 251 | 251 / 252 | 241 / 242 |
| Random · 4 | 225 / 229 | 228 / 230 | 210 / 212 |
| Random · 8 | 204 / 207 | 216 / 218 | 188 / 189 |

At 60k the teacher alone kept 230 of 288 four-step random paths, with 228 correct. Requiring agreement kept 212 with 210 correct. Both rules let two errors through. At 12k the teacher alone kept 274 of 288 and all 274 were correct. At eight random moves the 12k teacher kept 266 with 265 correct, compared with 218 and 216 at 60k. The early model offers better coverage here. A readability check can discard the very wall contacts the model needs to learn. The high accuracy among retained paths says little about discarded ones.

[Step through a wall attempt](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html#wall/60k/1/12) · [Watch a complete retrace](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html#reverse/60k/1/32). Compare the same random commands [at 12k](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html#random/12k/1/2) and [at 60k](/home/user/data/research/visual-motor-agent/exp_00469/comparison.html#random/60k/1/2). The viewer includes 48 example mazes at 12k and 60k, with full-set statistics at every checkpoint. All forecasts are in the data folder.

## How we tested the dreams

One shared [1M predictor](../00453-wall-moves/README.md) precedes the [12k pair](../00464-maze-teacher/README.md) and the [10% simulator query run](../00468-double-queries/README.md) at 24k, 36k, 48k and 60k. The student learned from acting in real mazes, with extra one-step simulator targets after 12k. The teacher slowly followed its weights. For this study we loaded all 11 snapshots independently and froze every weight, including [vision](../00451-paired-vision-tuning/README.md). No learning or simulator queries supplied new experience during imagination. All counts come from the same 288 open maze starts. The closed exam stayed sealed.

We used [vm454's prediction loop](../dev/longdream.py). Each call took 24 frames and returned eight. In free play the first output's five command lights determined a move. We painted the command strip on the last board, called the Transformer for the consequence, restored only the command strip on the first forecast and fed those raw board pixels back. Scripted trials supplied the commands. No template correction or simulated result entered the history. A separate simulator replayed the same moves for scoring and stopped free play at an actual successful click. We excluded the unpredictable replacement board.

- **Legal walk** followed a shortest route to the goal, then favored less visited neighbors and avoided reversing when possible.
- **Eight walls** included 24 legal moves and eight attempts to cross internal walls. We used the original [vm454 scripts](../00454-long-dreams/README.md), including small timing adjustments on 31 mazes.
- **Retrace** followed the first eight legal moves, reversed those eight moves and repeated the round trip.
- **Random** drew one fixed sequence of 32 uniform directions per maze with NumPy seed 48401. These could hit walls or outer edges. None of the four scripts clicked.
- **Own moves** let each model choose each command on its own imagined board. Models could take different paths on the same maze.

An intact dream requires every tile of every board to match its simulated counterpart through the stated step. This is stricter than reading the last board alone. The 90% guide is the longest tested horizon with at least 260 intact sequences and all 288 starts still eligible. It describes this particular set of routes. A dash in the guide means even the first step fell below 90%.

## Verification and limits

[Scoring](../dev/dreamcurve_scores.py) pairs outcomes on identical scripts. The [independent CPU check](../dev/dreamcurve_verify.py) reconstructs the commands, feedback histories, simulator results, eligibility, clicks, paired changes and scores. [Archive checks](../dev/dreamcurve_match.py) compare each opening and four-step dream with the saved forecasts and the common original's long trajectories with vm454. The 390 sampled CPU forecasts were within one gray level of the saved GPU images. The [additional diagnostics](../dev/dreamcurve_signals.py) read existing predictions and never change a command.

This is one stream of continued learning and one set of open starts. These snapshots share their training history. A difference between 12k and 60k cannot by itself establish that the extra simulator queries caused it. The model starts each dream at a maze opening. The results say less about starting partway through play or after a mistake. This evaluation does not measure the benefit of learning from dreams.

Run `make test run OUT=/tmp/vm469-copy` here with the vm451, vm454, vm464 and vm468 archives available. [Frozen evaluation](../dev/dreamcurve.py) · [Media](../dev/dreamcurve_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00469/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00469/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00469/tag-verification.log) passed 162 tests, the media tests and independent CPU checks. It reproduced all 55 sets of imagined trajectories at 11 frozen snapshots. Predictions, scores, viewer, figure and video matched byte for byte.

## Next

Start with the frozen 12k teacher for short exploratory branches and the 60k teacher as a comparison. Take real mid-game histories, try alternative actions for four moves and reject a branch at the first unreadable cursor or goal. Compare each retained dream with the simulator offline. Report how often errors slip through and how many useful wall contacts are discarded. If that check holds, test whether the student can improve its actions from dreams without teaching the world model to copy its own forecasts.
